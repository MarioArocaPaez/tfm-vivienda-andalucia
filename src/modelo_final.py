"""
Modelo final del trabajo: LightGBM con las variables ampliadas (texto, geografía y
renta) más la corrección por texto con un modelo de lenguaje, e intervalos de
predicción conformales.

Se construye con los hiperparámetros del reentreno ampliado
(data/procesado/resultados/texto_geo_renta/hiperparametros.json) y la clase
CorreccionTexto de redes_neuronales.py, de modo que reproduce exactamente las
cifras del notebook 03.

Intervalos de predicción
------------------------
Intervalos empíricos a partir de residuos fuera de muestra, inspirados en la
predicción conformal (no es el procedimiento CV+ formal, por lo que no se
presupone una garantía teórica de cobertura; se evalúa en prueba): con la misma
validación cruzada de 5 particiones se obtienen
predicciones fuera de muestra del modelo completo en entrenamiento (la corrección
por texto se ajusta anidada dentro de cada partición) y se calculan los cuantiles
de sus residuos en escala logarítmica. El intervalo de una vivienda nueva es

    [exp(pred + q_inf), exp(pred + q_sup)]

con q_inf y q_sup los cuantiles alpha/2 y 1 - alpha/2 de los residuos. Al trabajar
en logaritmo, el intervalo es multiplicativo (más ancho en euros para viviendas
caras) y asimétrico. Además de los cuantiles globales se calculan cuantiles por
grupo (casas frente a pisos y otros), porque el error de las casas es mayor
(calibración por grupos, como en la variante de Mondrian). Se guardan también
los cuantiles del modelo sin corrección por texto, que usa predecir.py cuando una
vivienda no tiene descripción.

Uso, desde la raíz del repositorio (~3 min):
    python src/modelo_final.py

Salida:
    data/procesado/resultados/modelo_final/predicciones_oof.csv      entrenamiento, fuera de muestra
    data/procesado/resultados/modelo_final/predicciones_prueba.csv   prueba, con intervalos 80 % y 90 %
    data/procesado/resultados/modelo_final/cuantiles_conformales.json   modelo final (con texto)
    data/procesado/resultados/modelo_final/cuantiles_tabular.json       solo LightGBM (sin texto)
    models/modelo_final.joblib                                       modelo ajustado con todo el entrenamiento
"""

import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelado import CV, MODELOS_DIR, RESULTADOS, metricas  # noqa: E402
from preprocesado import cargar_datos, cargar_particion, preparar  # noqa: E402
from redes_neuronales import GRUPOS, CorreccionTexto, cargar_embeddings  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

MODELO_TABULAR = "lightgbm"
SALIDA = os.path.join(RESULTADOS, "modelo_final")
NIVELES = (0.80, 0.90)


def grupo_vivienda(tipo):
    """Grupo para los intervalos por grupo: casas frente a pisos y otros."""
    return np.where(pd.Series(tipo).astype(str).str.lower().eq("casa"), "casa", "piso_otros")


def cuantiles_residuos(residuos, grupos, niveles=NIVELES):
    """Cuantiles inferior y superior de los residuos (log) para cada nivel, global y por grupo."""
    def calc(r):
        return {f"{int(n * 100)}": [float(np.quantile(r, (1 - n) / 2)), float(np.quantile(r, 1 - (1 - n) / 2))]
                for n in niveles}
    salida = {"global": calc(residuos)}
    for g in np.unique(grupos):
        salida[g] = calc(residuos[grupos == g])
    return salida


def intervalo(pred_log, grupos, cuantiles, nivel, por_grupo=True):
    """Intervalo en euros para un nivel (80 o 90) a partir de la predicción en log."""
    clave = f"{int(nivel * 100) if nivel < 1 else int(nivel)}"
    q = np.array([cuantiles[g if por_grupo else "global"][clave] for g in grupos])
    return np.exp(pred_log + q[:, 0]), np.exp(pred_log + q[:, 1])


def cargar_conjuntos():
    X_train, X_test, y_train, y_test, ctx = preparar(grupos=GRUPOS)
    particion = cargar_particion()
    ids = cargar_datos().merge(particion, on="id_anuncio")
    ids_train = ids.loc[ids["conjunto"] == "entrenamiento"]
    E_train = cargar_embeddings(ids_train["id_anuncio"])
    E_test = cargar_embeddings(ids.loc[ids["conjunto"] == "prueba", "id_anuncio"])
    return X_train, X_test, y_train, y_test, ctx, ids_train.reset_index(drop=True), E_train, E_test


def parametros():
    with open(os.path.join(RESULTADOS, "_".join(GRUPOS), "hiperparametros.json"), encoding="utf-8") as f:
        return json.load(f)[MODELO_TABULAR]


def main():
    os.makedirs(SALIDA, exist_ok=True)
    X_train, X_test, y_train, y_test, ctx, ctx_train, E_train, E_test = cargar_conjuntos()
    params = parametros()

    # --- predicciones fuera de muestra en entrenamiento (para los intervalos) ---
    t0 = time.time()
    oof_tab, oof_fin = np.zeros(len(y_train)), np.zeros(len(y_train))
    for i, (a, b) in enumerate(CV.split(X_train)):
        m = CorreccionTexto(MODELO_TABULAR, params).fit(X_train.iloc[a], y_train.iloc[a], E_train[a])
        oof_tab[b] = m.predict(X_train.iloc[b], E_train[b], con_texto=False)
        oof_fin[b] = m.predict(X_train.iloc[b], E_train[b])
        print(f"  partición {i + 1}/5 ({(time.time() - t0) / 60:.1f} min)", flush=True)

    grupos_train = grupo_vivienda(ctx_train["tipo_vivienda"])
    cuantiles = cuantiles_residuos(y_train.values - oof_fin, grupos_train)
    cuantiles_tabular = cuantiles_residuos(y_train.values - oof_tab, grupos_train)
    municipios_entrenamiento = sorted(ctx_train["cod_ine"].dropna().astype(int).astype(str).str.zfill(5).unique())

    # --- modelo con todo el entrenamiento y predicción en prueba ---
    modelo = CorreccionTexto(MODELO_TABULAR, params).fit(X_train, y_train, E_train)
    pred_tab = modelo.predict(X_test, E_test, con_texto=False)
    pred_fin = modelo.predict(X_test, E_test)
    grupos_test = grupo_vivienda(ctx["tipo_vivienda"])

    pred = ctx[["id_anuncio", "provincia", "municipio_ine", "tipo_vivienda", "es_capital", "precio_eur"]].copy()
    pred["grupo"] = grupos_test
    pred["pred_tabular"] = np.exp(pred_tab)
    pred["pred_final"] = np.exp(pred_fin)
    pred["correccion_texto_log"] = pred_fin - pred_tab
    for n in NIVELES:
        lo, hi = intervalo(pred_fin, grupos_test, cuantiles, n)
        pred[f"inf_{int(n * 100)}"], pred[f"sup_{int(n * 100)}"] = lo, hi
    pred.to_csv(os.path.join(SALIDA, "predicciones_prueba.csv"), index=False, encoding="utf-8-sig")

    oof = ctx_train[["id_anuncio", "provincia", "tipo_vivienda"]].copy()
    oof["log_precio"] = y_train.values
    oof["oof_tabular"], oof["oof_final"] = oof_tab, oof_fin
    oof.to_csv(os.path.join(SALIDA, "predicciones_oof.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(SALIDA, "cuantiles_conformales.json"), "w", encoding="utf-8") as f:
        json.dump(cuantiles, f, indent=2)
    with open(os.path.join(SALIDA, "cuantiles_tabular.json"), "w", encoding="utf-8") as f:
        json.dump(cuantiles_tabular, f, indent=2)

    joblib.dump({"modelo": modelo, "columnas": list(X_train.columns), "cuantiles": cuantiles,
                 "cuantiles_tabular": cuantiles_tabular, "municipios_entrenamiento": municipios_entrenamiento,
                 "grupos": GRUPOS, "modelo_tabular": MODELO_TABULAR}, os.path.join(MODELOS_DIR, "modelo_final.joblib"))

    m = metricas(y_test.values, pred_fin)
    print(f"\nModelo final en prueba: MAE {m['MAE_eur']:,.0f} € | MdAPE {m['MdAPE_pct']:.1f} % | R² {m['R2_eur']:.3f}")
    for n in NIVELES:
        k = int(n * 100)
        dentro = pred["precio_eur"].between(pred[f"inf_{k}"], pred[f"sup_{k}"])
        print(f"Intervalo {k} %: cobertura en prueba {dentro.mean():.1%} | "
              f"anchura relativa mediana {((pred[f'sup_{k}'] - pred[f'inf_{k}']) / pred['pred_final']).median():.0%}")
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
