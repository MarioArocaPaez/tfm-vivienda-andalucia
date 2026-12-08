"""
Experimento: ¿mejora el modelo separando las viviendas por tramos de precio?

Propuesta del tutor: el modelo falla sobre todo en los extremos de precio. Un
clasificador decide primero si la vivienda es barata, media o cara, y después se
aplica un regresor entrenado solo con las viviendas de ese tramo.

Variantes que se prueban, para tres pares de fronteras (percentiles 10/90, 15/85
y 20/80 del precio de entrenamiento):
- "duro": la vivienda va al regresor del tramo más probable según el clasificador;
- "suave": media de los tres regresores ponderada por la probabilidad de cada
  tramo, para que una frontera mal puesta no penalice tanto;
- "oráculo": cada vivienda va al regresor de su tramo real. No es utilizable (el
  tramo depende del precio que se quiere predecir), pero da el máximo que podría
  aportar la idea con un clasificador perfecto.
Cada regresor se entrena con su tramo ampliado 5 puntos de percentil por cada lado,
para que las viviendas cerca de la frontera no queden sin datos parecidos.

Todos los modelos son el LightGBM ampliado (variables de texto, geografía y renta)
con sus hiperparámetros; el clasificador usa los mismos hiperparámetros. Se compara
con ese mismo LightGBM entrenado con todas las viviendas. La corrección por texto
del modelo final se añade igual a cualquier variante, así que no cambia la
comparación y se deja fuera para aislar el efecto de los tramos.

Se evalúa con validación cruzada (5 particiones) en entrenamiento y en el conjunto
de prueba, con el R² en escala logarítmica y en euros, el MAE, el MdAPE global y el
MdAPE en el 10 % más barato y el 10 % más caro de cada conjunto.

Uso, desde la raíz del repositorio (después de python src/modelo_final.py):
    python src/experimento_tramos.py   # ~4 min

Salida:
    data/procesado/resultados/texto_geo_renta/experimento_tramos.csv
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelado import CV, RESULTADOS, construir  # noqa: E402
from modelo_final import MODELO_TABULAR, cargar_conjuntos, parametros  # noqa: E402
from redes_neuronales import GRUPOS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SALIDA = os.path.join(RESULTADOS, "_".join(GRUPOS), "experimento_tramos.csv")
FRONTERAS = ((0.10, 0.90), (0.15, 0.85), (0.20, 0.80))
SOLAPE = 0.05
SEMILLA = 42


def clasificador(params):
    """LightGBM de clasificación con los hiperparámetros del regresor."""
    p = {k: v for k, v in params.items() if k not in ("objective", "metric")}
    return LGBMClassifier(**p, random_state=SEMILLA, verbose=-1)


def por_tramos(X_a, y_a, X_b, params, inf, sup):
    """Predicciones (log) de las variantes por tramos para X_b, entrenando con (X_a, y_a)."""
    cortes = np.quantile(y_a, [inf, sup])
    tramo_a = np.digitize(y_a, cortes)                      # 0 barato, 1 medio, 2 caro
    proba = clasificador(params).fit(X_a, tramo_a).predict_proba(X_b)

    limites = [(-np.inf, np.quantile(y_a, inf + SOLAPE)),
               (np.quantile(y_a, inf - SOLAPE), np.quantile(y_a, sup + SOLAPE)),
               (np.quantile(y_a, sup - SOLAPE), np.inf)]
    preds = np.column_stack([
        construir(MODELO_TABULAR, params).fit(X_a[(y_a >= lo) & (y_a <= hi)], y_a[(y_a >= lo) & (y_a <= hi)]).predict(X_b)
        for lo, hi in limites])
    return {"duro": preds[np.arange(len(X_b)), proba.argmax(1)],
            "suave": (preds * proba).sum(1),
            "_preds": preds, "_cortes": cortes, "_tramo_pred": proba.argmax(1)}


def metricas(y_log, p_log):
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p / y - 1)
    q10, q90 = np.quantile(y, [0.10, 0.90])
    return {"R2_log": r2_score(y_log, p_log), "R2_eur": r2_score(y, p),
            "MAE": np.mean(np.abs(p - y)), "MdAPE": np.median(ape) * 100,
            "MdAPE_10_barato": np.median(ape[y <= q10]) * 100,
            "MdAPE_10_caro": np.median(ape[y >= q90]) * 100}


def main():
    t0 = time.time()
    X_train, X_test, y_train, y_test = cargar_conjuntos()[:4]
    y_tr, y_te = y_train.values, y_test.values
    params = parametros()

    # Predicciones de cada variante: fuera de muestra en entrenamiento y en prueba
    variantes = ["referencia"] + [f"{v} {int(i * 100)}/{int(s * 100)}" for i, s in FRONTERAS
                                  for v in ("duro", "suave", "oráculo")]
    oof = {v: np.zeros(len(y_tr)) for v in variantes}
    prueba = {}
    acierto = {}   # recall del clasificador en los tramos extremos (validación cruzada)

    def evaluar(X_a, y_a, X_b, y_b, destino, idx):
        destino["referencia"][idx] = construir(MODELO_TABULAR, params).fit(X_a, y_a).predict(X_b)
        for inf, sup in FRONTERAS:
            nombre = f"{int(inf * 100)}/{int(sup * 100)}"
            r = por_tramos(X_a, y_a, X_b, params, inf, sup)
            destino[f"duro {nombre}"][idx] = r["duro"]
            destino[f"suave {nombre}"][idx] = r["suave"]
            real = np.digitize(y_b, r["_cortes"])
            destino[f"oráculo {nombre}"][idx] = r["_preds"][np.arange(len(y_b)), real]
            if destino is oof:
                a = acierto.setdefault(nombre, {"barato": [0, 0], "caro": [0, 0]})
                for k, t in (("barato", 0), ("caro", 2)):
                    a[k][0] += int(((real == t) & (r["_tramo_pred"] == t)).sum())
                    a[k][1] += int((real == t).sum())

    for i, (a, b) in enumerate(CV.split(X_train)):
        evaluar(X_train.iloc[a], y_tr[a], X_train.iloc[b], y_tr[b], oof, b)
        print(f"  partición {i + 1}/5 ({(time.time() - t0) / 60:.1f} min)", flush=True)
    prueba = {v: np.zeros(len(y_te)) for v in variantes}
    evaluar(X_train, y_tr, X_test, y_te, prueba, np.arange(len(y_te)))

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
    print("\nValidación cruzada:")
    print(res[["variante"] + [c for c in res if c.startswith("CV_")]].round(4).to_string(index=False))
    print("\nConjunto de prueba:")
    print(res[["variante"] + [c for c in res if c.startswith("prueba_")]].round(4).to_string(index=False))
    print("\nAcierto del clasificador en los tramos extremos (validación cruzada):")
    for nombre, a in acierto.items():
        print(f"  {nombre}: baratas {a['barato'][0] / a['barato'][1]:.0%} · caras {a['caro'][0] / a['caro'][1]:.0%}")
    print(f"\nGuardado en {SALIDA} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
