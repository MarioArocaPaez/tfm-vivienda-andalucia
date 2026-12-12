"""
Auditoría de los datos y de los resultados del modelo final.

Comprobaciones rápidas (no reentrena el modelo) que responden a preguntas que un
evaluador puede hacer sobre la validez de los resultados:

1. Referencia inmobiliaria sencilla: precio = superficie x mediana del precio por m²
   de las viviendas de entrenamiento del mismo municipio y tipo (si hay menos de
   MIN_COMPARABLES, la provincia y tipo; si no, la provincia). Se evalúa en
   validación cruzada y en prueba, frente al modelo final.
2. Distribución del error del modelo final en prueba: porcentaje de viviendas con
   error menor del 10, 20 y 30 % y percentiles del error porcentual.
3. Intervalos de predicción por segmentos: cobertura y anchura por tramo de precio,
   tipo de vivienda, provincia y costa frente a interior.
4. Sesgo de selección: anuncios con ficha de detalle validada frente a los que la
   perdieron (desaparecidos del portal o no validados), con las variables del listado.
5. Casi duplicados entre entrenamiento y prueba: misma vivienda publicada con
   pequeñas diferencias (otra agencia, otro precio), que la deduplicación exacta no
   detecta. Se recalculan las métricas de prueba sin ellos.

Uso, desde la raíz del repositorio (~1 min; requiere haber ejecutado modelo_final.py):
    python src/auditoria.py

Salida:
    data/procesado/resultados/auditoria/*.csv
    doc/figuras/auditoria/sesgo_seleccion.png
"""

import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from limpieza import a_bool  # noqa: E402
from modelado import CV, RESULTADOS  # noqa: E402
from modelo_final import grupo_vivienda  # noqa: E402
from preprocesado import cargar_datos, preparar  # noqa: E402
from redes_neuronales import GRUPOS, cargar_embeddings  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RESULTADOS, "auditoria")
FIGURAS = os.path.join(RAIZ, "doc", "figuras", "auditoria")
ENRIQUECIDO = os.path.join(RAIZ, "data", "procesado", "fotocasa_andalucia_enriquecido.csv")
MIN_COMPARABLES = 5
TRAMOS = [0, 100_000, 200_000, 400_000, 1_000_000, np.inf]
ETIQUETAS_TRAMOS = ["< 100 mil", "100-200 mil", "200-400 mil", "400 mil-1 M", "> 1 M"]
AZUL, NARANJA = "#1A1A8C", "#E9A23B"


def resumen(y, p):
    """Métricas en euros a partir de precios reales y predichos (euros)."""
    ape = np.abs(p - y) / y
    return {"n": len(y), "MAE_eur": np.mean(np.abs(p - y)), "MdAPE_pct": np.median(ape) * 100,
            "R2_log": r2_score(np.log(y), np.log(p)), "R2_eur": r2_score(y, p)}


def tramo(precio):
    return pd.cut(precio, TRAMOS, labels=ETIQUETAS_TRAMOS, right=False)


# ----------------------------------------------------------------------
# 1. Referencia por precio por m² de comparables
# ----------------------------------------------------------------------
def referencia_m2(entreno, objetivo):
    """Superficie x mediana de €/m² de comparables de entrenamiento (municipio > provincia)."""
    e = entreno.assign(eur_m2=entreno["precio_eur"] / entreno["superficie_m2"], g=grupo_vivienda(entreno["tipo_vivienda"]))
    o = objetivo.assign(g=grupo_vivienda(objetivo["tipo_vivienda"]))
    pred = pd.Series(np.nan, index=o.index)
    nivel = pd.Series("", index=o.index)
    for claves, nombre in [(["municipio_ine", "g"], "municipio y tipo"), (["provincia", "g"], "provincia y tipo"),
                           (["provincia"], "provincia")]:
        tabla = e.groupby(claves)["eur_m2"].agg(["median", "size"])
        tabla = tabla[tabla["size"] >= MIN_COMPARABLES]["median"].rename("m")
        m = o[claves].merge(tabla, left_on=claves, right_index=True, how="left")["m"].values
        nuevos = pred.isna().values & ~np.isnan(m)
        pred[nuevos] = o.loc[nuevos, "superficie_m2"].values * m[nuevos]
        nivel[nuevos] = nombre
    return pred.values, nivel.values


def punto_referencia(df, pred):
    entreno = df[df["conjunto"] == "entrenamiento"].reset_index(drop=True)
    prueba = df[df["conjunto"] == "prueba"].reset_index(drop=True)

    oof = np.zeros(len(entreno))
    for a, b in CV.split(entreno):
        oof[b] = referencia_m2(entreno.iloc[a], entreno.iloc[b])[0]
    p_te, nivel = referencia_m2(entreno, prueba)

    oof_final = pd.read_csv(os.path.join(RESULTADOS, "modelo_final", "predicciones_oof.csv"), dtype={"id_anuncio": str})
    oof_final = entreno[["id_anuncio"]].merge(oof_final, on="id_anuncio", how="left")
    p_fin = prueba[["id_anuncio"]].merge(pred, on="id_anuncio")["pred_final"].values

    filas = [
        {"modelo": "superficie x €/m² de comparables", "evaluacion": "validación cruzada",
         **resumen(entreno["precio_eur"].values, oof)},
        {"modelo": "modelo final", "evaluacion": "validación cruzada",
         **resumen(entreno["precio_eur"].values, np.exp(oof_final["oof_final"].values))},
        {"modelo": "superficie x €/m² de comparables", "evaluacion": "prueba",
         **resumen(prueba["precio_eur"].values, p_te)},
        {"modelo": "modelo final", "evaluacion": "prueba", **resumen(prueba["precio_eur"].values, p_fin)},
    ]
    res = pd.DataFrame(filas)
    niveles = pd.Series(nivel).value_counts(normalize=True).mul(100).round(1)
    return res, niveles


# ----------------------------------------------------------------------
# 2 y 3. Distribución del error e intervalos por segmentos
# ----------------------------------------------------------------------
def distribucion_error(pred):
    ape = (pred["pred_final"] - pred["precio_eur"]).abs() / pred["precio_eur"] * 100
    filas = []
    for nombre, m in [("todas", slice(None)), ("casa", pred["grupo"] == "casa"),
                      ("piso y otros", pred["grupo"] == "piso_otros")]:
        a = ape[m]
        filas.append({"segmento": nombre, "n": len(a),
                      **{f"error<{k}%": (a < k).mean() * 100 for k in (10, 20, 30)},
                      "P50_APE": a.quantile(0.5), "P75_APE": a.quantile(0.75), "P90_APE": a.quantile(0.9)})
    return pd.DataFrame(filas)


def intervalos_por_segmento(pred):
    p = pred.assign(
        tramo=tramo(pred["precio_eur"]).astype(str),
        costa=np.where(pred["dist_costa_km"] <= 10, "costa (≤ 10 km)", "interior"),
        dentro80=pred["precio_eur"].between(pred["inf_80"], pred["sup_80"]),
        dentro90=pred["precio_eur"].between(pred["inf_90"], pred["sup_90"]),
        anchura80=pred["sup_80"] - pred["inf_80"],
    )
    p["anchura80_rel"] = p["anchura80"] / p["pred_final"] * 100
    filas = []
    for dimension in ["todas", "tramo", "grupo", "provincia", "costa"]:
        grupos = [("todas", p)] if dimension == "todas" else list(p.groupby(dimension, observed=True))
        for valor, g in grupos:
            filas.append({"dimension": dimension, "valor": valor, "n": len(g),
                          "cobertura80_pct": g["dentro80"].mean() * 100, "cobertura90_pct": g["dentro90"].mean() * 100,
                          "anchura80_mediana_eur": g["anchura80"].median(),
                          "anchura80_mediana_rel_pct": g["anchura80_rel"].median()})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------
# 4. Sesgo de selección
# ----------------------------------------------------------------------
def sesgo_seleccion():
    df = pd.read_csv(ENRIQUECIDO, usecols=["id_anuncio", "provincia", "tipo_vivienda", "precio_eur",
                                           "superficie_m2", "detalle_validado"],
                     dtype={"id_anuncio": str}, low_memory=False)
    df["grupo"] = np.where(a_bool(df["detalle_validado"]), "con ficha validada", "sin ficha validada")
    df["eur_m2"] = df["precio_eur"] / df["superficie_m2"]

    resumen_num = df.groupby("grupo").agg(
        n=("id_anuncio", "size"), precio_mediano=("precio_eur", "median"),
        precio_p25=("precio_eur", lambda s: s.quantile(0.25)), precio_p75=("precio_eur", lambda s: s.quantile(0.75)),
        superficie_mediana=("superficie_m2", "median"), eur_m2_mediano=("eur_m2", "median"))
    a = df.loc[df["grupo"] == "con ficha validada", "precio_eur"].dropna()
    b = df.loc[df["grupo"] == "sin ficha validada", "precio_eur"].dropna()
    mw = stats.mannwhitneyu(a, b)
    provincias = pd.crosstab(df["provincia"], df["grupo"], normalize="columns").mul(100).round(1)
    tipos = pd.crosstab(df["tipo_vivienda"], df["grupo"], normalize="columns").mul(100).round(1)
    chi_prov = stats.chi2_contingency(pd.crosstab(df["provincia"], df["grupo"]))
    perdidos_por_tramo = (df.assign(tramo=tramo(df["precio_eur"]))
                          .groupby("tramo", observed=True)["grupo"]
                          .apply(lambda s: (s == "sin ficha validada").mean() * 100).rename("pct_sin_ficha"))
    pruebas = pd.DataFrame([
        {"prueba": "Mann-Whitney precio", "estadistico": mw.statistic, "p_valor": mw.pvalue},
        {"prueba": "chi-cuadrado provincia", "estadistico": chi_prov[0], "p_valor": chi_prov[1]},
    ])

    os.makedirs(FIGURAS, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(np.log10(20_000), np.log10(5_000_000), 40)
    for nombre, color in [("con ficha validada", AZUL), ("sin ficha validada", NARANJA)]:
        v = np.log10(df.loc[df["grupo"] == nombre, "precio_eur"].dropna().clip(20_000, 5_000_000))
        ax.hist(v, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{nombre} (n = {len(v):,})".replace(",", "."))
    ax.set_xticks(np.log10([30_000, 100_000, 300_000, 1_000_000, 3_000_000]))
    ax.set_xticklabels(["30 mil", "100 mil", "300 mil", "1 M", "3 M"])
    ax.set_xlabel("Precio de oferta (€, escala logarítmica)")
    ax.set_ylabel("Densidad")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "sesgo_seleccion.png"), dpi=200)
    plt.close(fig)
    return resumen_num, provincias, tipos, pruebas, perdidos_por_tramo


# ----------------------------------------------------------------------
# 5. Casi duplicados entre entrenamiento y prueba
# ----------------------------------------------------------------------
def casi_duplicados(df, pred, tolerancia=0.05, similitud=0.95):
    entreno = df[df["conjunto"] == "entrenamiento"].reset_index(drop=True)
    prueba = df[df["conjunto"] == "prueba"].reset_index(drop=True)
    E_tr = cargar_embeddings(entreno["id_anuncio"])
    E_te = cargar_embeddings(prueba["id_anuncio"])

    claves = ["municipio_ine", "tipo_vivienda", "habitaciones", "banos"]
    pares = prueba.reset_index().merge(entreno.reset_index(), on=claves, suffixes=("_te", "_tr"))
    pares = pares[
        ((pares["superficie_m2_te"] - pares["superficie_m2_tr"]).abs() <= tolerancia * pares["superficie_m2_te"])
        & ((pares["precio_eur_te"] - pares["precio_eur_tr"]).abs() <= tolerancia * pares["precio_eur_te"])]
    pares = pares.assign(similitud_texto=np.einsum("ij,ij->i", E_te[pares["index_te"]], E_tr[pares["index_tr"]]))

    sospechosos_ficha = set(pares["id_anuncio_te"])
    sospechosos_texto = set(pares.loc[pares["similitud_texto"] >= similitud, "id_anuncio_te"])

    p = prueba[["id_anuncio", "precio_eur"]].merge(pred[["id_anuncio", "pred_final"]], on="id_anuncio")
    filas = [{"conjunto de prueba": "completo", **resumen(p["precio_eur"].values, p["pred_final"].values)}]
    for nombre, ids in [("sin casi duplicados por ficha (±5 % precio y superficie)", sospechosos_ficha),
                        ("sin casi duplicados por ficha y texto (similitud ≥ 0,95)", sospechosos_texto)]:
        q = p[~p["id_anuncio"].isin(ids)]
        filas.append({"conjunto de prueba": nombre, "excluidas": len(ids),
                      **resumen(q["precio_eur"].values, q["pred_final"].values)})
    return pd.DataFrame(filas)


def main():
    os.makedirs(SALIDA, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    particion = pd.read_csv(os.path.join(os.path.dirname(RESULTADOS), "particion.csv"), dtype={"id_anuncio": str})
    df = cargar_datos().merge(particion, on="id_anuncio")
    ctx_test = preparar(grupos=GRUPOS)[4]
    pred = pd.read_csv(os.path.join(RESULTADOS, "modelo_final", "predicciones_prueba.csv"), dtype={"id_anuncio": str})
    pred = pred.merge(ctx_test[["id_anuncio", "dist_costa_km"]], on="id_anuncio", how="left")

    def guardar(tabla, nombre, titulo, index=False):
        tabla.to_csv(os.path.join(SALIDA, f"{nombre}.csv"), index=index, encoding="utf-8-sig")
        print(f"\n=== {titulo} ===\n{tabla.round(3).to_string(index=index)}")

    ref, niveles = punto_referencia(df, pred)
    guardar(ref, "referencia_m2", "1. Referencia superficie x €/m² de comparables frente al modelo final")
    print("Nivel de comparables usado en prueba (%):", niveles.to_dict())

    guardar(distribucion_error(pred), "distribucion_error", "2. Distribución del error porcentual en prueba")
    guardar(intervalos_por_segmento(pred), "intervalos_segmentos", "3. Intervalos de predicción por segmentos (prueba)")

    resumen_num, provincias, tipos, pruebas, por_tramo = sesgo_seleccion()
    guardar(resumen_num, "sesgo_seleccion_resumen", "4. Sesgo de selección: anuncios con y sin ficha validada",
            index=True)
    guardar(provincias, "sesgo_seleccion_provincias", "4b. Distribución por provincia (%)", index=True)
    guardar(tipos, "sesgo_seleccion_tipos", "4c. Distribución por tipo de vivienda (%)", index=True)
    guardar(por_tramo.to_frame(), "sesgo_seleccion_tramos", "4d. Porcentaje sin ficha validada por tramo de precio",
            index=True)
    guardar(pruebas, "sesgo_seleccion_pruebas", "4e. Contrastes")

    guardar(casi_duplicados(df, pred), "casi_duplicados", "5. Métricas de prueba sin casi duplicados")
    print(f"\nGuardado en {SALIDA} y {FIGURAS}")


if __name__ == "__main__":
    main()
