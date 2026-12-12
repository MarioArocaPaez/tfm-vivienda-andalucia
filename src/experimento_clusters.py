"""
Experimento: ¿mejora el modelo con el clúster de cada vivienda como variable?

Se agrupan las viviendas con k-medias sobre todas las variables del modelo
(estandarizadas, con los huecos rellenados con la mediana) y el número de clúster
se añade al LightGBM ampliado como variable categórica. También se prueba a
añadir, en vez del número, la distancia de la vivienda a cada centro, que
describe su posición respecto a todos los grupos.

Número de clústeres: se elige con el coeficiente de silueta (Silhouette), probando
k = 2..20 con la parte de entrenamiento de cada partición, y se usa la k con mayor
coeficiente medio. Como análisis de sensibilidad se prueban además k = 5, 10 y 20.

Para no filtrar información, el escalado y los clústeres se ajustan solo con la
parte de entrenamiento de cada partición (y con todo el entrenamiento para el
conjunto de prueba). No usan el precio, así que no hay fuga del objetivo, pero se
mantiene la misma disciplina que en el resto de experimentos.

Se compara con el mismo LightGBM sin la variable, en validación cruzada (5
particiones) y en el conjunto de prueba.

Uso, desde la raíz del repositorio (después de python src/modelo_final.py):
    python src/experimento_clusters.py   # ~3 min

Salida:
    data/procesado/resultados/texto_geo_renta/experimento_clusters.csv
    data/procesado/resultados/texto_geo_renta/silueta_clusters.csv   coeficiente por k (todo el entrenamiento)
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelado import CV, RESULTADOS, construir  # noqa: E402
from modelo_final import MODELO_TABULAR, cargar_conjuntos, parametros  # noqa: E402
from redes_neuronales import GRUPOS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SALIDA = os.path.join(RESULTADOS, "_".join(GRUPOS), "experimento_clusters.csv")
KS = (5, 10, 20)
RANGO_K = range(2, 21)
MUESTRA_SILUETA = 3000  # la silueta es cuadrática en n: se calcula sobre una muestra fija
SEMILLA = 42
SALIDA_SILUETA = os.path.join(RESULTADOS, "_".join(GRUPOS), "silueta_clusters.csv")


def preparar_z(X_a, X_b):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_a)
    return prep.transform(X_a), prep.transform(X_b)


def silueta(Z):
    """Coeficiente de silueta medio para cada k de RANGO_K (k-medias sobre Z)."""
    return {k: silhouette_score(Z, KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit_predict(Z),
                                sample_size=min(MUESTRA_SILUETA, len(Z)), random_state=SEMILLA)
            for k in RANGO_K}


def mejor_k(Z):
    s = silueta(Z)
    return max(s, key=s.get)


def con_clusters(X_a, X_b, k, modo):
    """Añade a X_a y X_b el clúster (o las distancias a los centros) ajustado con X_a."""
    Z_a, Z_b = preparar_z(X_a, X_b)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(Z_a)
    X_a, X_b = X_a.copy(), X_b.copy()
    if modo == "clúster":
        cats = list(range(k))
        X_a["cluster"] = pd.Categorical(km.labels_, categories=cats)
        X_b["cluster"] = pd.Categorical(km.predict(Z_b), categories=cats)
    else:
        for j, (da, db) in enumerate(zip(km.transform(Z_a).T, km.transform(Z_b).T)):
            X_a[f"dist_cluster_{j}"], X_b[f"dist_cluster_{j}"] = da, db
    return X_a, X_b


def metricas(y_log, p_log):
    y, p = np.exp(y_log), np.exp(p_log)
    return {"R2_log": r2_score(y_log, p_log), "R2_eur": r2_score(y, p),
            "MAE": np.mean(np.abs(p - y)), "MdAPE": np.median(np.abs(p / y - 1)) * 100}


def main():
    t0 = time.time()
    X_train, X_test, y_train, y_test = cargar_conjuntos()[:4]
    y_tr, y_te = y_train.values, y_test.values
    params = parametros()
    variantes = (["referencia"] + [f"{m} k silueta" for m in ("clúster", "distancias")]
                 + [f"{m} k={k}" for m in ("clúster", "distancias") for k in KS])

    # Coeficiente de silueta con todo el entrenamiento (para documentar la elección de k)
    sil = silueta(preparar_z(X_train, X_train)[0])
    pd.DataFrame({"k": list(sil), "silueta": list(sil.values())}).to_csv(SALIDA_SILUETA, index=False,
                                                                          encoding="utf-8-sig")
    print("Coeficiente de silueta (entrenamiento completo):",
          ", ".join(f"k={k}: {v:.3f}" for k, v in sil.items()), flush=True)
    elegidas = []

    def evaluar(X_a, y_a, X_b):
        salida = {"referencia": construir(MODELO_TABULAR, params).fit(X_a, y_a).predict(X_b)}
        k_sil = mejor_k(preparar_z(X_a, X_a)[0])  # elegida solo con la parte de entrenamiento
        elegidas.append(k_sil)
        for m in ("clúster", "distancias"):
            for nombre, k in [(f"{m} k silueta", k_sil)] + [(f"{m} k={k}", k) for k in KS]:
                A, B = con_clusters(X_a, X_b, k, m)
                salida[nombre] = construir(MODELO_TABULAR, params).fit(A, y_a).predict(B)
        return salida

    oof = {v: np.zeros(len(y_tr)) for v in variantes}
    for i, (a, b) in enumerate(CV.split(X_train)):
        r = evaluar(X_train.iloc[a], y_tr[a], X_train.iloc[b])
        for v in variantes:
            oof[v][b] = r[v]
        print(f"  partición {i + 1}/5: k por silueta = {elegidas[-1]} ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
    prueba = evaluar(X_train, y_tr, X_test)
    print(f"  k por silueta con todo el entrenamiento (para prueba) = {elegidas[-1]}")

    filas = []
    for v in variantes:
        fila = {"variante": v}
        fila.update({f"CV_{k}": x for k, x in metricas(y_tr, oof[v]).items()})
        fila.update({f"prueba_{k}": x for k, x in metricas(y_te, prueba[v]).items()})
        filas.append(fila)
    res = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    res.to_csv(SALIDA, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\n" + res.round(4).to_string(index=False))
    print(f"\nk elegidas por silueta en las 5 particiones: {elegidas[:5]}; con todo el entrenamiento: {elegidas[5]}")
    print(f"\nGuardado en {SALIDA} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
