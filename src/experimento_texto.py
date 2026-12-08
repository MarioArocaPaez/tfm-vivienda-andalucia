"""
Experimento: ¿mejora la corrección por texto con un modelo de lenguaje más grande?

El modelo final corrige la predicción del LightGBM con una regresión ridge sobre los
embeddings de la descripción (multilingual-e5-small, 384 dimensiones), entrenada con
los residuos fuera de muestra del LightGBM. Aquí se repite exactamente ese
procedimiento con los embeddings de modelos E5 más grandes (base, 768 dimensiones, y
large, 1024), para ver si captan mejor lo que el anuncio dice de la vivienda
(calidades, vistas, primera línea...).

Para que la comparación sea limpia, en cada partición se entrena una sola vez el
LightGBM y sus residuos internos (como en CorreccionTexto) y sobre ellos se ajusta
una ridge distinta para cada conjunto de embeddings. Con e5-small reproduce las
cifras del modelo final.

Requiere haber calculado antes los embeddings de los modelos que se quieran probar
(se usan los que existan):
    python src/embeddings_texto.py --modelo base    # ~15-30 min en CPU
    python src/embeddings_texto.py --modelo large   # ~45-90 min en CPU

Uso, desde la raíz del repositorio:
    python src/experimento_texto.py   # ~2 min

Salida:
    data/procesado/resultados/texto_geo_renta/experimento_texto.csv
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embeddings_texto import MODELOS, fichero  # noqa: E402
from modelado import CV, RESULTADOS, construir, metricas, metricas_cv  # noqa: E402
from modelo_final import MODELO_TABULAR, cargar_conjuntos, parametros  # noqa: E402
from preprocesado import cargar_datos  # noqa: E402
from redes_neuronales import ALPHAS_RIDGE, GRUPOS, INTERNA, cargar_embeddings  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SALIDA = os.path.join(RESULTADOS, "_".join(GRUPOS), "experimento_texto.csv")


def main():
    t0 = time.time()
    X_train, X_test, y_train, y_test, _, ctx_train = cargar_conjuntos()[:6]
    params = parametros()

    # Embeddings disponibles, en el mismo orden de filas que X_train / X_test
    particion = pd.read_csv(os.path.join(os.path.dirname(RESULTADOS), "particion.csv"), dtype={"id_anuncio": str})
    ids = cargar_datos().merge(particion, on="id_anuncio")
    id_tr = ids.loc[ids["conjunto"] == "entrenamiento", "id_anuncio"]
    id_te = ids.loc[ids["conjunto"] == "prueba", "id_anuncio"]
    assert (id_tr.values == ctx_train["id_anuncio"].values).all()
    emb = {}
    for tam in MODELOS:
        f = fichero(tam)
        if os.path.exists(f):
            emb[tam] = (cargar_embeddings(id_tr, f), cargar_embeddings(id_te, f))
            print(f"  embeddings {tam}: {emb[tam][0].shape[1]} dimensiones")
        else:
            print(f"  embeddings {tam}: no encontrados ({os.path.relpath(f)}), se omite")
    if len(emb) < 2:
        print("\nCalcula primero los embeddings de otro modelo, p. ej.: python src/embeddings_texto.py --modelo base")
        return

    variantes = ["sin texto"] + [f"e5-{t}" for t in emb]
    oof = {v: np.zeros(len(y_train)) for v in variantes}
    prueba = {}

    def ajustar(X_a, y_a, X_b, idx_a, idx_b, conjunto_b):
        """LightGBM + residuos internos una vez; una ridge por cada conjunto de embeddings."""
        residuo = y_a.values - cross_val_predict(construir(MODELO_TABULAR, params), X_a, y_a, cv=INTERNA)
        base = construir(MODELO_TABULAR, params).fit(X_a, y_a).predict(X_b)
        salida = {"sin texto": base}
        for tam, (E_tr, E_te) in emb.items():
            E_a = E_tr[idx_a]
            E_b = E_tr[idx_b] if conjunto_b == "entrenamiento" else E_te
            salida[f"e5-{tam}"] = base + RidgeCV(alphas=ALPHAS_RIDGE).fit(E_a, residuo).predict(E_b)
        return salida

    for i, (a, b) in enumerate(CV.split(X_train)):
        r = ajustar(X_train.iloc[a], y_train.iloc[a], X_train.iloc[b], a, b, "entrenamiento")
        for v in variantes:
            oof[v][b] = r[v]
        print(f"  partición {i + 1}/5 ({(time.time() - t0) / 60:.1f} min)", flush=True)
    prueba = ajustar(X_train, y_train, X_test, np.arange(len(y_train)), None, "prueba")

    filas = []
    for v in variantes:
        cv = metricas_cv(y_train, oof[v])
        te = metricas(y_test.values, prueba[v])
        filas.append({
            "variante": v,
            "CV_MAE_eur": cv["CV_MAE_eur"], "CV_MdAPE_pct": cv["CV_MdAPE_pct"],
            "CV_R2_log": r2_score(y_train, oof[v]), "CV_R2_eur": r2_score(np.exp(y_train), np.exp(oof[v])),
            "prueba_MAE_eur": te["MAE_eur"], "prueba_MdAPE_pct": te["MdAPE_pct"],
            "prueba_R2_log": r2_score(y_test, prueba[v]), "prueba_R2_eur": r2_score(np.exp(y_test), np.exp(prueba[v])),
        })
    res = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    res.to_csv(SALIDA, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\n" + res.round(4).to_string(index=False))
    print(f"\nGuardado en {SALIDA} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
