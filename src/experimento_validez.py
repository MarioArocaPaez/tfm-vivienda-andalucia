"""
Experimentos de validez del modelo final: fuga por el texto y validación espacial.

1. ¿Aprovecha la corrección por texto el precio escrito en el anuncio?
   Alrededor del 18 % de las descripciones menciona algún importe en euros y en torno
   al 8 % menciona su propio precio ("Precio: 250.000 €"). Si el modelo de lenguaje
   recogiera esas cifras, parte de la mejora por texto sería una fuga de información.
   Se repite la corrección por texto con los embeddings calculados tras tapar los
   importes (embeddings_texto.py --sin-importes) y se compara con la original, en
   total y solo en los anuncios que mencionan su propio precio.

2. ¿Generaliza el modelo a zonas que no ha visto?
   La validación cruzada aleatoria mide la capacidad de estimar viviendas nuevas en
   zonas conocidas: viviendas de la misma urbanización pueden caer unas en
   entrenamiento y otras en validación. Aquí se repite la validación cruzada del
   modelo final completo (LightGBM + corrección por texto) con dos particiones
   espaciales: por municipio (GroupKFold, ningún municipio de validación aparece en
   entrenamiento) y por bloques geográficos de 20 x 20 km.

Ninguna de las dos pruebas usa el conjunto de prueba: todo es validación cruzada
sobre entrenamiento.

Requiere antes:
    python src/embeddings_texto.py --sin-importes   # ~5-10 min en CPU

Uso, desde la raíz del repositorio:
    python src/experimento_validez.py   # ~10 min

Salida (data/procesado/resultados/auditoria/):
    validez_texto.csv      corrección por texto con y sin importes
    validez_espacial.csv   validación aleatoria frente a espacial
"""

import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embeddings_texto import fichero  # noqa: E402
from modelado import CV, RESULTADOS, construir  # noqa: E402
from modelo_final import MODELO_TABULAR, cargar_conjuntos, parametros  # noqa: E402
from redes_neuronales import ALPHAS_RIDGE, INTERNA, CorreccionTexto, cargar_embeddings  # noqa: E402
from variables_extra import _KM_LAT, _KM_LON  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SALIDA = os.path.join(RESULTADOS, "auditoria")
BLOQUE_KM = 20


def resumen(y_log, pred_log):
    """Métricas sobre todas las predicciones fuera de muestra juntas."""
    y, p = np.exp(y_log), np.exp(pred_log)
    ape = np.abs(p - y) / y
    return {"n": len(y), "MAE_eur": np.mean(np.abs(p - y)), "MdAPE_pct": np.median(ape) * 100,
            "R2_log": r2_score(y_log, pred_log), "R2_eur": r2_score(y, p)}


def menciona_su_precio(textos, precios, tolerancia=0.03):
    """True si el texto contiene una cifra que coincide (±3 %) con el precio del anuncio."""
    patron = re.compile(r"\d{1,3}(?:[.\s,]\d{3})+|\d{4,7}")

    def una(texto, precio):
        cifras = [int(re.sub(r"\D", "", c)) for c in patron.findall(texto)]
        return any(c > 0 and abs(c - precio) / precio < tolerancia for c in cifras)
    return np.array([una(t, p) for t, p in zip(textos, precios)])


# ----------------------------------------------------------------------
def experimento_texto(X, y, ctx):
    f_sin = fichero("small", sin_importes=True)
    if not os.path.exists(f_sin):
        print(f"  Faltan {os.path.relpath(f_sin)}: ejecuta antes python src/embeddings_texto.py --sin-importes")
        return None
    emb = {"original": cargar_embeddings(ctx["id_anuncio"]),
           "sin importes": cargar_embeddings(ctx["id_anuncio"], f_sin)}
    params = parametros()
    oof = {v: np.zeros(len(y)) for v in ["sin texto", *emb]}
    t0 = time.time()
    for i, (a, b) in enumerate(CV.split(X)):
        X_a, y_a = X.iloc[a], y.iloc[a]
        residuo = y_a.values - cross_val_predict(construir(MODELO_TABULAR, params), X_a, y_a, cv=INTERNA)
        base = construir(MODELO_TABULAR, params).fit(X_a, y_a).predict(X.iloc[b])
        oof["sin texto"][b] = base
        for v, E in emb.items():
            oof[v][b] = base + RidgeCV(alphas=ALPHAS_RIDGE).fit(E[a], residuo).predict(E[b])
        print(f"  texto: partición {i + 1}/5 ({(time.time() - t0) / 60:.1f} min)", flush=True)

    textos = (ctx["titulo"].fillna("") + ". " + ctx["descripcion"].fillna("")).values
    con_precio = menciona_su_precio(textos, ctx["precio_eur"].values)
    filas = []
    for subconjunto, m in [("todos", np.ones(len(y), bool)), ("mencionan su precio", con_precio),
                           ("no lo mencionan", ~con_precio)]:
        for v, p in oof.items():
            filas.append({"subconjunto": subconjunto, "variante": v, **resumen(y.values[m], p[m])})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------
def bloques(ctx):
    """Identificador de bloque geográfico de BLOQUE_KM x BLOQUE_KM (o municipio si no hay coordenadas)."""
    x = np.floor(ctx["longitud"] * _KM_LON / BLOQUE_KM)
    yy = np.floor(ctx["latitud"] * _KM_LAT / BLOQUE_KM)
    bloque = x.astype("Int64").astype(str) + "_" + yy.astype("Int64").astype(str)
    return bloque.where(ctx["latitud"].notna() & ctx["longitud"].notna(), "mun_" + ctx["municipio_ine"].astype(str))


def experimento_espacial(X, y, ctx):
    E = cargar_embeddings(ctx["id_anuncio"])
    params = parametros()
    esquemas = {
        "aleatoria (KFold)": list(CV.split(X)),
        "por municipio (GroupKFold)": list(GroupKFold(5).split(X, y, ctx["municipio_ine"])),
        f"por bloques de {BLOQUE_KM} km (GroupKFold)": list(GroupKFold(5).split(X, y, bloques(ctx))),
    }
    filas, t0 = [], time.time()
    for nombre, particiones in esquemas.items():
        oof_tab, oof_fin = np.zeros(len(y)), np.zeros(len(y))
        for a, b in particiones:
            m = CorreccionTexto(MODELO_TABULAR, params).fit(X.iloc[a], y.iloc[a], E[a])
            oof_tab[b] = m.predict(X.iloc[b], E[b], con_texto=False)
            oof_fin[b] = m.predict(X.iloc[b], E[b])
        print(f"  espacial: {nombre} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        for segmento, mask in [("todas", np.ones(len(y), bool)), ("capitales", ctx["es_capital"].values == 1),
                               ("resto de municipios", ctx["es_capital"].values == 0)]:
            filas.append({"validacion": nombre, "segmento": segmento, "modelo": "LightGBM",
                          **resumen(y.values[mask], oof_tab[mask])})
            filas.append({"validacion": nombre, "segmento": segmento, "modelo": "final (con texto)",
                          **resumen(y.values[mask], oof_fin[mask])})
    return pd.DataFrame(filas)


def main():
    t0 = time.time()
    os.makedirs(SALIDA, exist_ok=True)
    X, _, y, _, _, ctx = cargar_conjuntos()[:6]
    pd.set_option("display.width", 200)

    print("1. Corrección por texto con y sin importes")
    texto = experimento_texto(X, y, ctx)
    if texto is not None:
        texto.to_csv(os.path.join(SALIDA, "validez_texto.csv"), index=False, encoding="utf-8-sig")
        print("\n" + texto.round(4).to_string(index=False) + "\n")

    print("2. Validación aleatoria frente a espacial")
    esp = experimento_espacial(X, y, ctx)
    esp.to_csv(os.path.join(SALIDA, "validez_espacial.csv"), index=False, encoding="utf-8-sig")
    print("\n" + esp.round(4).to_string(index=False))
    print(f"\nGuardado en {SALIDA} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
