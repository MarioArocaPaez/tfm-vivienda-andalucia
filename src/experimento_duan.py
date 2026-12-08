"""
Experimento: corrección de Duan al devolver las predicciones a euros.

El modelo predice log(precio). Al deshacer el logaritmo con exp() se obtiene una
estimación de la mediana del precio, no de su media: como exp() es convexa,
E[precio] = exp(predicción) · E[exp(residuo)], que es mayor. La corrección de
Duan (smearing, Duan 1983) estima ese factor sin suponer ninguna distribución, como
la media de exp(residuo) sobre residuos fuera de muestra, y multiplica por él las
predicciones en euros.

Lo esperable: al predecir la media, mejoran las métricas cuadráticas (RMSE y R² en
euros); al dejar de predecir la mediana, empeoran las absolutas (MAE y MdAPE), que se
minimizan precisamente con la mediana.

Variantes:
- "sin corrección": exp(predicción), lo que usa el modelo final;
- "Duan global": un único factor para todas las viviendas;
- "Duan por grupo": un factor para casas y otro para pisos y otros, ya que sus
  residuos tienen dispersiones distintas (como en los intervalos Mondrian).

No reentrena nada: usa las predicciones guardadas por modelo_final.py.
- Validación cruzada: el factor de cada partición se estima con los residuos fuera
  de muestra de las otras cuatro.
- Prueba: el factor se estima con todos los residuos fuera de muestra del
  entrenamiento.

Uso, desde la raíz del repositorio (después de python src/modelo_final.py):
    python src/experimento_duan.py   # segundos

Salida:
    data/procesado/resultados/modelo_final/experimento_duan.csv
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelado import CV  # noqa: E402
from modelo_final import SALIDA, grupo_vivienda  # noqa: E402

FICHERO = os.path.join(SALIDA, "experimento_duan.csv")


def factores(residuos, grupos):
    """Factor de Duan global y por grupo: media de exp(residuo)."""
    r = pd.Series(np.exp(residuos))
    return {"global": r.mean(), **r.groupby(np.asarray(grupos)).mean().to_dict()}


def aplicar(pred_eur, grupos, f, variante):
    if variante == "sin corrección":
        return pred_eur
    if variante == "Duan global":
        return pred_eur * f["global"]
    return pred_eur * pd.Series(grupos).map(f).to_numpy()


def metricas(y, p):
    return {"R2_eur": r2_score(y, p), "RMSE_eur": np.sqrt(mean_squared_error(y, p)),
            "MAE_eur": mean_absolute_error(y, p), "MdAPE_pct": np.median(np.abs(p / y - 1)) * 100,
            "sesgo_medio_pct": (p.sum() / y.sum() - 1) * 100}


def main():
    oof = pd.read_csv(os.path.join(SALIDA, "predicciones_oof.csv"))
    prueba = pd.read_csv(os.path.join(SALIDA, "predicciones_prueba.csv"))
    oof["grupo"] = grupo_vivienda(oof["tipo_vivienda"])
    residuo = (oof["log_precio"] - oof["oof_final"]).to_numpy()
    y_tr, p_tr, g_tr = np.exp(oof["log_precio"]).to_numpy(), np.exp(oof["oof_final"]).to_numpy(), oof["grupo"].to_numpy()
    y_te, p_te, g_te = prueba["precio_eur"].to_numpy(), prueba["pred_final"].to_numpy(), prueba["grupo"].to_numpy()

    variantes = ("sin corrección", "Duan global", "Duan por grupo")
    filas = []
    f_total = factores(residuo, g_tr)
    for v in variantes:
        # Validación cruzada: factor estimado con las otras particiones
        p_cv = np.zeros(len(y_tr))
        for a, b in CV.split(oof):
            p_cv[b] = aplicar(p_tr[b], g_tr[b], factores(residuo[a], g_tr[a]), v)
        fila = {"variante": v}
        fila.update({f"CV_{k}": x for k, x in metricas(y_tr, p_cv).items()})
        fila.update({f"prueba_{k}": x for k, x in metricas(y_te, aplicar(p_te, g_te, f_total, v)).items()})
        filas.append(fila)

    res = pd.DataFrame(filas)
    res.to_csv(FICHERO, index=False, encoding="utf-8-sig")
    print("Factores de Duan (residuos fuera de muestra del entrenamiento): "
          + ", ".join(f"{k} {x:.4f}" for k, x in f_total.items()))
    pd.set_option("display.width", 200)
    print("\nValidación cruzada:")
    print(res[["variante"] + [c for c in res if c.startswith("CV_")]].round(4).to_string(index=False))
    print("\nConjunto de prueba:")
    print(res[["variante"] + [c for c in res if c.startswith("prueba_")]].round(4).to_string(index=False))
    print(f"\nGuardado en {FICHERO}")


if __name__ == "__main__":
    main()
