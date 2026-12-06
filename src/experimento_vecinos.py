"""
Experimento: ¿mejora el modelo con el precio de las viviendas cercanas?

Hipótesis: parte del error del modelo ampliado se debe a que no conoce bien la
ubicación de la vivienda dentro del municipio. Si fuera así, el precio por m² de
las viviendas cercanas (lo que haría un tasador buscando comparables) debería
reducirlo.

Variables que se prueban, para cada vivienda:
- mediana del log(precio/m²) de sus 5, 10 y 25 vecinas más cercanas;
- media de ese log(precio/m²) en las 10 más cercanas, ponderada por la distancia;
- distancia (km) a la vecina más lejana de cada grupo, como medida de densidad;
- variante "mismo tipo": las mismas variables usando solo vecinas del mismo grupo
  (casas frente a pisos y otros), ya que su precio por m² es muy distinto.

Para no filtrar el precio, las variables se calculan dentro de cada pliegue de la
validación cruzada: las viviendas de validación solo buscan vecinas entre las de
entrenamiento del pliegue, y cada vivienda de entrenamiento se excluye a sí misma.
Se evalúa con el LightGBM ampliado (mismos hiperparámetros) y, con --reajustar,
volviendo a ajustar los hiperparámetros con Optuna (25 pruebas).

Resultado (ver memoria, sección de ampliación): no hay mejora apreciable; el modelo
ya recoge el nivel de precios de la zona, y estas variables no se incorporan.

Uso, desde la raíz del repositorio (después de python src/modelo_final.py):
    python src/experimento_vecinos.py              # ~1 min
    python src/experimento_vecinos.py --reajustar  # ~8 min más

Salida:
    data/procesado/resultados/texto_geo_renta/experimento_vecinos.csv
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelado import CV, RESULTADOS, construir, espacio, metricas_cv  # noqa: E402
from modelo_final import cargar_conjuntos, grupo_vivienda, parametros  # noqa: E402
from redes_neuronales import GRUPOS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

SALIDA = os.path.join(RESULTADOS, "_".join(GRUPOS), "experimento_vecinos.csv")
R_TIERRA_KM = 6371.0
KS = (5, 10, 25)
PRUEBAS_OPTUNA = 25


def distancias_km(lat1, lon1, lat2, lon2):
    """Matriz de distancias de haversine (km) entre dos conjuntos de puntos."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2[None, :] - lat1[:, None]) / 2) ** 2
         + np.cos(lat1)[:, None] * np.cos(lat2)[None, :] * np.sin((lon2[None, :] - lon1[:, None]) / 2) ** 2)
    return 2 * R_TIERRA_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def vecinos(ref, obj, excluir_propio):
    """Variables de vecinas para las viviendas de 'obj' usando solo las de 'ref'.

    ref y obj tienen latitud, longitud y (ref) log_pm2. Con excluir_propio, obj es
    ref y cada vivienda no se cuenta como vecina de sí misma.

    La búsqueda es exhaustiva y los empates de distancia (frecuentes: muchos anuncios
    comparten coordenadas) se resuelven siempre por el orden de las viviendas, de modo
    que el resultado es idéntico en cualquier ordenador y versión de las librerías.
    """
    salida = pd.DataFrame(index=obj.index, dtype=float)
    r = ref.dropna(subset=["latitud", "longitud"])
    o = obj[obj[["latitud", "longitud"]].notna().all(axis=1)]
    dist = distancias_km(o.latitud, o.longitud, r.latitud, r.longitud)
    if excluir_propio:
        propia = pd.Series(np.arange(len(r)), index=r.index).reindex(o.index).values
        dist[np.arange(len(o)), propia] = np.inf
    idx = np.argsort(dist, axis=1, kind="stable")[:, :max(KS)]
    dist_km = np.take_along_axis(dist, idx, axis=1)
    v = r.log_pm2.values[idx]
    for k in KS:
        salida.loc[o.index, f"vec_logpm2_med_{k}"] = np.median(v[:, :k], axis=1)
        salida.loc[o.index, f"vec_dist_km_{k}"] = dist_km[:, k - 1]
    peso = 1 / (dist_km[:, :10] + 0.05)
    salida.loc[o.index, "vec_logpm2_pond_10"] = (v[:, :10] * peso).sum(1) / peso.sum(1)
    return salida


def vecinos_mismo_tipo(ref, obj, excluir_propio, grupo):
    partes = []
    for g in ("casa", "piso_otros"):
        r, o = ref[grupo.loc[ref.index] == g], obj[grupo.loc[obj.index] == g]
        if len(o):
            partes.append(vecinos(r, o, excluir_propio))
    return pd.concat(partes).reindex(obj.index).add_suffix("_tipo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reajustar", action="store_true", help="volver a ajustar los hiperparámetros con Optuna")
    args = ap.parse_args()

    X_train, _, y_train, _, _, ctx_train, _, _ = cargar_conjuntos()
    params = parametros()
    grupo = pd.Series(grupo_vivienda(ctx_train["tipo_vivienda"]), index=X_train.index)
    base = X_train.assign(log_pm2=y_train.values - np.log(X_train.superficie_m2.values))

    # Variables de vecinas calculadas dentro de cada pliegue (una sola vez)
    pliegues = []
    for a, b in CV.split(X_train):
        ia, ib = X_train.index[a], X_train.index[b]
        extra_a = pd.concat([vecinos(base.loc[ia], base.loc[ia], True),
                             vecinos_mismo_tipo(base.loc[ia], base.loc[ia], True, grupo)], axis=1)
        extra_b = pd.concat([vecinos(base.loc[ia], base.loc[ib], False),
                             vecinos_mismo_tipo(base.loc[ia], base.loc[ib], False, grupo)], axis=1)
        pliegues.append((a, b, extra_a, extra_b))
    todas = list(pliegues[0][2].columns)
    variantes = {
        "LightGBM ampliado (referencia)": [],
        "+ precio de las vecinas": [c for c in todas if not c.endswith("_tipo")],
        "+ precio de las vecinas del mismo tipo": [c for c in todas if c.endswith("_tipo")],
    }

    def oof(columnas, p):
        pred = np.zeros(len(y_train))
        for a, b, extra_a, extra_b in pliegues:
            Xa, Xb = X_train.iloc[a], X_train.iloc[b]
            if columnas:
                Xa, Xb = pd.concat([Xa, extra_a[columnas]], axis=1), pd.concat([Xb, extra_b[columnas]], axis=1)
            pred[b] = construir("lightgbm", p).fit(Xa, y_train.iloc[a]).predict(Xb)
        return pred

    def rmse_log(pred):
        return float(np.mean([np.sqrt(np.mean((y_train.iloc[te] - pred[te]) ** 2)) for _, te in CV.split(y_train)]))

    def fila(nombre, pred, reajustado):
        m = metricas_cv(y_train, pred)
        return {"variante": nombre, "hiperparametros_reajustados": reajustado, "CV_RMSE_log": rmse_log(pred),
                "CV_MAE_eur": m["CV_MAE_eur"], "CV_MdAPE_pct": m["CV_MdAPE_pct"], "CV_R2_eur": m["CV_R2_eur"]}

    filas = []
    for nombre, columnas in variantes.items():
        filas.append(fila(nombre, oof(columnas, params), False))
        print(f"  {nombre}: RMSE log {filas[-1]['CV_RMSE_log']:.4f}", flush=True)

    if args.reajustar:
        mejor = min(filas[1:], key=lambda f: f["CV_RMSE_log"])["variante"]
        for nombre in ["LightGBM ampliado (referencia)", mejor]:
            t0 = time.time()
            estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
            estudio.enqueue_trial(params)
            estudio.optimize(lambda t: rmse_log(oof(variantes[nombre], espacio("lightgbm", t))), n_trials=PRUEBAS_OPTUNA)
            filas.append(fila(nombre, oof(variantes[nombre], estudio.best_params), True))
            print(f"  {nombre} (reajustado, {(time.time() - t0) / 60:.1f} min): "
                  f"RMSE log {filas[-1]['CV_RMSE_log']:.4f}", flush=True)

    res = pd.DataFrame(filas)
    res.to_csv(SALIDA, index=False, encoding="utf-8-sig")
    print("\n" + res.round(4).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
