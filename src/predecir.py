"""
Predicción del precio de una vivienda nueva con el modelo final del trabajo.

A partir de las características de una vivienda (las mismas que aparecen en un
anuncio) devuelve el precio de oferta estimado, sus intervalos de predicción del
80 % y el 90 % y los factores que más pesan en la estimación.

El usuario solo tiene que dar los datos de la vivienda. El resto de variables del
modelo se calculan igual que en el entrenamiento:
- contexto municipal (población del INE, compraventas del MIVAU y renta del ADRH),
  a partir del nombre del municipio;
- valor medio de compraventa provincial del MIVAU, nuevo o de segunda mano según
  la antigüedad de la vivienda;
- distancias a la costa y a la capital, desde las coordenadas;
- indicadores de texto y corrección por texto, desde el título y la descripción.

Requisitos: el modelo entrenado (models/modelo_final.joblib, ver modelo_final.py) y
las fuentes oficiales descargadas (data/externos/ y data/procesado/mivau_*.csv).
La corrección por texto necesita además sentence-transformers; si no está
instalado, o el anuncio no tiene descripción, se usa solo el modelo tabular.

Uso desde Python:
    from predecir import Predictor
    p = Predictor()
    r = p.predecir({"provincia": "Sevilla", "municipio": "Dos Hermanas", "tipo_vivienda": "piso",
                    "superficie_m2": 90, "habitaciones": 3, "banos": 2,
                    "latitud": 37.283, "longitud": -5.921, "ascensor": True})
    r["precio"], r["intervalo_80"]

Uso desde la terminal (una vivienda o una lista en JSON):
    python src/predecir.py ejemplos/vivienda.json
    python src/predecir.py ejemplos/vivienda.json --sin-texto
"""

import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enriquecer_fotocasa as enr  # noqa: E402
import variables_extra  # noqa: E402
from limpieza import ANTIGUEDADES  # noqa: E402
from modelado import MODELOS_DIR  # noqa: E402
from modelo_final import NIVELES, grupo_vivienda, intervalo  # noqa: E402
from preprocesado import BINARIAS, CATEGORICAS, DATOS, NUMERICAS, cargar_particion  # noqa: E402

MODELO_FINAL = os.path.join(MODELOS_DIR, "modelo_final.joblib")

# Punto medio de cada intervalo de antigüedad del portal (igual que en limpieza.py)
ANTIGUEDAD_ANOS = dict(zip(ANTIGUEDADES, [0.5, 3.0, 7.5, 15.0, 25.0, 40.0, 60.0, 85.0, 100.0]))

# Categoría que se asigna cuando el dato no se conoce (igual que en la limpieza)
DESCONOCIDO = {"estado": "Desconocido", "orientacion": "Desconocida", "tipo_vivienda": "sin especificar"}

# Límites aproximados de Andalucía, para detectar coordenadas erróneas
LATITUD, LONGITUD = (35.9, 38.8), (-7.6, -1.6)

# Nombres legibles de las variables para la explicación
NOMBRES = {
    "superficie_m2": "Superficie", "log_superficie": "Superficie", "habitaciones": "Habitaciones",
    "banos": "Baños", "planta_num": "Planta", "superficie_terreno_m2": "Superficie de parcela",
    "antiguedad_anos": "Antigüedad", "latitud": "Ubicación (latitud)", "longitud": "Ubicación (longitud)",
    "log_poblacion": "Población del municipio", "mivau_trans_por_1000hab": "Compraventas por habitante",
    "mivau_trans_total_4t": "Compraventas en el municipio", "mivau_valor_medio_ref_eur": "Valor medio provincial (MIVAU)",
    "dist_costa_km": "Distancia a la costa", "dist_capital_km": "Distancia a la capital",
    "renta_neta_persona": "Renta del municipio", "es_capital": "Capital de provincia",
    "parking": "Garaje", "jardin": "Jardín", "calefaccion": "Calefacción", "aire_acondicionado": "Aire acondicionado", "cocina_equipada": "Cocina equipada",
    "puerta_blindada": "Puerta blindada", "electrodomesticos": "Electrodomésticos", "balcon": "Balcón", "domotica": "Domótica",
    "obra_nueva": "Obra nueva", "tipo_vivienda": "Tipo de vivienda", "estado": "Estado",
    "orientacion": "Orientación", "provincia": "Provincia",
}


def _nombre(columna):
    for cat in CATEGORICAS:
        if columna.startswith(cat + "_"):
            return NOMBRES[cat]
    if columna.startswith("txt_"):
        return "Texto: " + columna[4:].replace("_", " ")
    return NOMBRES.get(columna, columna.replace("_", " ").capitalize())


def _si_no(v):
    if isinstance(v, str):
        return int(v.strip().lower() in {"true", "si", "sí", "1", "yes"})
    return int(bool(v)) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 0


class Predictor:
    """Carga el modelo final y el contexto municipal una sola vez y predice viviendas."""

    def __init__(self, ruta_modelo=MODELO_FINAL, usar_texto=True):
        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(f"No existe {ruta_modelo}: ejecuta antes python src/modelo_final.py")
        guardado = joblib.load(ruta_modelo)
        self.modelo = guardado["modelo"]
        self.columnas = guardado["columnas"]
        self.cuantiles = guardado["cuantiles"]
        # Intervalos calibrados con el modelo sin texto (modelos guardados antes de este cambio no los tienen)
        self.cuantiles_tabular = guardado.get("cuantiles_tabular", guardado["cuantiles"])
        self.municipios_muestra = guardado.get("municipios_entrenamiento")
        if self.municipios_muestra is not None:
            self.municipios_muestra = set(self.municipios_muestra)
        self.categorias = {c: [col[len(c) + 1:] for col in self.columnas if col.startswith(c + "_")]
                           for c in CATEGORICAS}
        self._cargar_contexto()
        self.usar_texto = usar_texto
        self._codificador = None

    # ------------------------------------------------------------------
    # Contexto municipal y provincial (mismas fuentes y cálculos que enriquecer_fotocasa.py)
    # ------------------------------------------------------------------
    def _cargar_contexto(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ine = enr.cargar_ine()
            miv, ultimos, _ = enr.cargar_mivau_municipal(ine)
            ref = enr.cargar_mivau_provincial(ultimos)
        renta, _ = variables_extra.cargar_renta()
        mun = ine.merge(miv, on="cod_ine", how="left")
        mun["mivau_trans_total_4t"] = mun[["mivau_trans_segunda_4t", "mivau_trans_nueva_4t"]].sum(axis=1, min_count=1)
        mun["mivau_trans_por_1000hab"] = (mun.mivau_trans_total_4t / mun.poblacion_2025 * 1000).round(2)
        mun["renta_neta_persona"] = mun.cod_ine.astype(int).map(renta)
        mun["es_capital"] = (mun.municipio_ine == mun.provincia).astype(int)
        self.municipios = mun.set_index(["provincia", "clave"])
        self.valor_provincial = ref.set_index("provincia")
        # Municipios con viviendas en el entrenamiento: se guardan en el modelo; si es un modelo
        # antiguo, se obtienen de los datos y la partición (solo el conjunto de entrenamiento)
        if getattr(self, "municipios_muestra", None) is None and os.path.exists(DATOS):
            muestra = pd.read_csv(DATOS, usecols=["id_anuncio", "cod_ine"], encoding="utf-8-sig",
                                  dtype={"id_anuncio": str})
            muestra = muestra.merge(cargar_particion(muestra), on="id_anuncio")
            muestra = muestra[muestra["conjunto"] == "entrenamiento"]
            self.municipios_muestra = set(muestra.cod_ine.dropna().astype(int).astype(str).str.zfill(5))

    def _municipio(self, provincia, municipio):
        buscado = enr.ZONAS.get((provincia, municipio), municipio)
        clave = enr.norm(buscado)
        if (provincia, clave) not in self.municipios.index:
            candidatos = [m for (p, c), m in zip(self.municipios.index, self.municipios.municipio_ine)
                          if p == provincia and clave and clave[:4] in c]
            pista = f" ¿Quizá: {', '.join(candidatos[:5])}?" if candidatos else ""
            raise ValueError(f"Municipio no encontrado en {provincia}: «{municipio}».{pista}")
        return self.municipios.loc[(provincia, clave)]

    # ------------------------------------------------------------------
    # Construcción de las variables del modelo
    # ------------------------------------------------------------------
    def variables(self, viviendas):
        """DataFrame con las columnas exactas del modelo a partir de una lista de viviendas (dicts)."""
        df = pd.DataFrame(viviendas).copy()
        avisos = [[] for _ in range(len(df))]
        for c in ["provincia", "municipio", "superficie_m2"]:
            if c not in df or df[c].isna().any():
                raise ValueError(f"Falta el dato obligatorio «{c}»")
        provincias = sorted(enr.PROV_COD.values())
        if not df.provincia.isin(provincias).all():
            raise ValueError(f"Provincia no válida: {sorted(set(df.provincia) - set(provincias))}. Opciones: {provincias}")
        # Coordenadas: muy recomendables (de ellas salen la ubicación y las distancias), pero
        # el modelo admite su ausencia, igual que en los anuncios que no las tenían
        for c in ["latitud", "longitud"]:
            df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
        fuera = (df.latitud.notna() & ~df.latitud.between(*LATITUD)) | \
                (df.longitud.notna() & ~df.longitud.between(*LONGITUD))
        if fuera.any():
            raise ValueError("Coordenadas fuera de Andalucía (latitud 35,9–38,8; longitud −7,6 a −1,6)")
        for i in np.flatnonzero(df.latitud.isna() | df.longitud.isna()):
            avisos[i].append("Sin coordenadas: no se pueden calcular la ubicación exacta ni las distancias, "
                             "y la estimación es menos precisa.")

        # Contexto del municipio
        filas = [self._municipio(p, m) for p, m in zip(df.provincia, df.municipio)]
        for c in ["cod_ine", "municipio_ine", "poblacion_2025", "mivau_trans_total_4t",
                  "mivau_trans_por_1000hab", "renta_neta_persona", "es_capital"]:
            df[c] = [f[c] for f in filas]
        if self.municipios_muestra is not None:
            for i, cod in enumerate(df.cod_ine):
                if cod not in self.municipios_muestra:
                    avisos[i].append("El municipio no está en la muestra de entrenamiento: "
                                     "la predicción es una extrapolación y puede ser menos fiable.")

        # Antigüedad: años o categoría del portal
        if "antiguedad_anos" not in df:
            df["antiguedad_anos"] = df.get("antiguedad", pd.Series([None] * len(df))).map(ANTIGUEDAD_ANOS)
        df["antiguedad_anos"] = pd.to_numeric(df["antiguedad_anos"], errors="coerce")

        # Binarias: si no se indican, se consideran ausentes (como en el anuncio)
        for c in BINARIAS:
            if c != "es_capital":
                df[c] = df[c].map(_si_no) if c in df else 0
        df["obra_nueva"] = (df.obra_nueva.astype(bool) | (df.antiguedad_anos < 1)).astype(int)

        # Valor de referencia del MIVAU: vivienda nueva u usada
        prov = self.valor_provincial.loc[df.provincia]
        df["mivau_valor_medio_ref_eur"] = np.where(df.obra_nueva == 1, prov.mivau_valor_medio_nueva_eur.values,
                                                   prov.mivau_valor_medio_segunda_eur.values).round(0)

        # Numéricas y transformaciones
        for c in NUMERICAS:
            if c not in df:
                df[c] = np.nan
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["log_superficie"] = np.log(df.superficie_m2)
        df["log_poblacion"] = np.log(df.poblacion_2025.astype(float))

        # Categóricas: valor desconocido -> categoría «Desconocido»; valor inválido -> error
        for c in CATEGORICAS:
            if c == "provincia":
                continue
            df[c] = df[c].fillna(DESCONOCIDO[c]) if c in df else DESCONOCIDO[c]
            invalidos = set(df[c]) - set(self.categorias[c])
            if invalidos:
                raise ValueError(f"Valor no válido para «{c}»: {sorted(invalidos)}. "
                                 f"Opciones: {self.categorias[c]}")

        # Variables ampliadas: texto, geografía y renta
        for c in ["titulo", "descripcion"]:
            df[c] = df[c].fillna("") if c in df else ""
        df = pd.concat([df, variables_extra.variables_texto(df), variables_extra.variables_geo(df)], axis=1)

        # Mismo orden y codificación que preprocesado.preparar(); las categorías one-hot que no
        # aparecen en esta vivienda quedan a 0
        extra = [v for g in variables_extra.GRUPOS.values() for v in g]
        X = pd.get_dummies(df[NUMERICAS + BINARIAS + CATEGORICAS + extra], columns=CATEGORICAS, dtype=int)
        X = X.reindex(columns=self.columnas, fill_value=0)
        return X, df, avisos

    # ------------------------------------------------------------------
    # Texto
    # ------------------------------------------------------------------
    def embeddings(self, titulos, descripciones):
        """Embeddings del modelo de lenguaje (como en embeddings_texto.py). None si no se pueden calcular."""
        if self._codificador is None:
            try:
                from embeddings_texto import LONGITUD_MAXIMA, MODELO
                from sentence_transformers import SentenceTransformer
                self._codificador = SentenceTransformer(MODELO, device="cpu")
                self._codificador.max_seq_length = LONGITUD_MAXIMA
            except Exception as e:  # sin la librería o sin conexión para descargar el modelo
                warnings.warn(f"No se puede calcular la corrección por texto ({e}); se usa solo el modelo tabular.")
                self.usar_texto = False
                return None
        textos = ["passage: " + t + ". " + d for t, d in zip(titulos, descripciones)]
        return self._codificador.encode(textos, normalize_embeddings=True, convert_to_numpy=True)

    # ------------------------------------------------------------------
    # Predicción
    # ------------------------------------------------------------------
    def predecir_lote(self, viviendas, E=None, explicar=True, n_factores=5):
        """Predice una lista de viviendas. E: embeddings ya calculados (opcional)."""
        if isinstance(viviendas, dict):
            viviendas = [viviendas]
        X, df, avisos = self.variables(viviendas)
        con_texto = np.zeros(len(df), dtype=bool)
        log_tab = self.modelo.predict(X, None, con_texto=False)
        correccion = np.zeros(len(df))
        # El modelo representa título + descripción; sin ningún texto no se aplica la corrección
        hay_texto = ((df.titulo.str.strip() + df.descripcion.str.strip()) != "").values
        if E is None and self.usar_texto and hay_texto.any():
            E = self.embeddings(df.titulo, df.descripcion)
        if E is not None:
            con_texto = hay_texto
            correccion = np.where(con_texto, self.modelo.ridge_.predict(E), 0.0)
        log_pred = log_tab + correccion

        grupos = grupo_vivienda(df.tipo_vivienda)
        resultados = []
        contribuciones = self.modelo.base_.predict(X, pred_contrib=True) if explicar else None
        for i in range(len(df)):
            r = {"municipio": df.municipio_ine.iloc[i], "provincia": df.provincia.iloc[i],
                 "precio": float(np.exp(log_pred[i])), "precio_sin_texto": float(np.exp(log_tab[i])),
                 "con_correccion_texto": bool(con_texto[i]), "avisos": avisos[i]}
            if not con_texto[i]:
                r["avisos"].append("Sin corrección por texto (no hay título ni descripción, o no se ha podido "
                                   "calcular): la estimación usa solo las variables estructuradas.")
            for n in NIVELES:
                cuantiles = self.cuantiles if con_texto[i] else self.cuantiles_tabular
                lo, hi = intervalo(log_pred[i:i + 1], grupos[i:i + 1], cuantiles, n)
                r[f"intervalo_{int(n * 100)}"] = (float(lo[0]), float(hi[0]))
            if explicar:
                r["factores"] = self._factores(contribuciones[i], correccion[i], n_factores)
            resultados.append(r)
        return resultados

    def predecir(self, vivienda, **kw):
        """Predice una sola vivienda (dict) y devuelve un dict con el resultado."""
        return self.predecir_lote([vivienda], **kw)[0]

    def _factores(self, contrib, correccion, n):
        """Factores que más mueven la predicción, en % sobre el precio (SHAP de LightGBM)."""
        efectos = pd.Series(contrib[:-1], index=self.columnas).groupby(_nombre).sum()
        if correccion:
            efectos["Descripción del anuncio"] = correccion
        principales = efectos.reindex(efectos.abs().sort_values(ascending=False).index[:n])
        return [(nombre, float(np.expm1(v) * 100)) for nombre, v in principales.items()]


# ----------------------------------------------------------------------
def _imprimir(r):
    print(f"\n{r['municipio']} ({r['provincia']})")
    print(f"  Precio estimado: {r['precio']:,.0f} €".replace(",", "."))
    for n in NIVELES:
        lo, hi = r[f"intervalo_{int(n * 100)}"]
        print(f"  Intervalo {int(n * 100)} %: {lo:,.0f} € – {hi:,.0f} €".replace(",", "."))
    if r.get("factores"):
        print("  Factores principales:")
        for nombre, pct in r["factores"]:
            print(f"    {nombre:<34} {pct:+6.1f} %".replace(".", ","))
    for a in r["avisos"]:
        print(f"  Aviso: {a}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Estima el precio de oferta de una o varias viviendas.")
    ap.add_argument("fichero", help="JSON con una vivienda (objeto) o varias (lista)")
    ap.add_argument("--sin-texto", action="store_true", help="no usar la corrección por texto")
    args = ap.parse_args()
    with open(args.fichero, encoding="utf-8") as f:
        viviendas = json.load(f)
    p = Predictor(usar_texto=not args.sin_texto)
    for r in p.predecir_lote(viviendas):
        _imprimir(r)


if __name__ == "__main__":
    main()
