"""
Mapa interactivo de las predicciones del modelo final.

Sitúa en un mapa de Andalucía todas las viviendas de la muestra con su precio real
y el precio predicho por el modelo final. Todas las predicciones son fuera de
muestra:
- conjunto de prueba: predicción del modelo final entrenado con todo el entrenamiento;
- conjunto de entrenamiento: predicción de la validación cruzada (cada vivienda la
  predice un modelo que no la ha visto).

Cada punto se colorea, a elección, por la precisión de la predicción (tramos de error
absoluto: <10 %, 10-20 %, 20-35 % y >35 %), por si el precio real cae dentro del
intervalo del 80 % o por la dirección del error (sobrestima o infravalora). Al pulsarlo
se muestran sus datos, el precio real, el predicho, el intervalo de predicción del 80 % y
los factores que más han movido su precio (valores SHAP del modelo que hizo esa
predicción; ver contribuciones()).
El panel lateral permite buscar un municipio, filtrar y ver las métricas de las
viviendas visibles. Usa la misma identidad visual que el panel de resultados.

El mapa contiene datos de los anuncios extraídos, que no se publican (ver README),
así que se genera en local, en una carpeta que git ignora. Se abre con cualquier
navegador (necesita conexión para cargar el mapa base).

Versión pública: con --publico se genera una versión anonimizada para publicar en
GitHub Pages (docs/mapa.html): sin título ni enlace de los anuncios y con las
coordenadas llevadas a una cuadrícula de ~1 km y desplazadas al azar dentro de su
celda, de modo que no se puede localizar el anuncio original.

Uso, desde la raíz del repositorio (después de python src/modelo_final.py):
    python src/mapa_predicciones.py            # genera el mapa completo (local)
    python src/mapa_predicciones.py --servir   # lo genera y lo sirve en la red local
    python src/mapa_predicciones.py --publico  # genera la versión anonimizada en docs/

Móvil: en Android se puede abrir el HTML directamente, pero el iPhone lo muestra con
su previsualizador, que no ejecuta JavaScript, y sale en blanco. Con --servir el mapa
se sirve desde este ordenador a la red wifi local y se abre en Safari con la dirección
que se indica (móvil y ordenador en la misma wifi). Los datos no salen de la red local.

Salida:
    data/procesado/resultados/modelo_final/mapa_predicciones.html
"""

import argparse
import http.server
import json
import os
import socket
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo_final import SALIDA, grupo_vivienda, intervalo  # noqa: E402
from preprocesado import DATOS  # noqa: E402
from predecir import _nombre  # noqa: E402

FICHERO = os.path.join(SALIDA, "mapa_predicciones.html")
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FICHERO_PUBLICO = os.path.join(RAIZ, "docs", "mapa.html")
CELDA_GRADOS = 0.01  # cuadrícula de anonimización: ~1,1 km en latitud y ~0,9 km en longitud
UMBRAL_ACIERTO = 0.10  # modo «dirección»: |error| por debajo del cual el punto se pinta en gris
TRAMOS = [0.10, 0.20, 0.35]  # modo «precisión»: límites de los tramos de error absoluto
FUENTES = os.path.join(RAIZ, "docs", "fuentes")
REPO = "https://github.com/MarioArocaPaez/tfm-vivienda-andalucia"
EXPLICACIONES = os.path.join(SALIDA, "explicaciones_shap.csv")  # caché de las contribuciones SHAP
N_FACTORES = 4  # factores que se muestran en la ficha de cada vivienda
N_VECINAS = 20  # viviendas más cercanas para el precio de referencia de la zona
TEXTO_SEMANTICO = "Descripción del anuncio"
PALABRAS = {"atico": "ático", "inversion": "inversión", "primera linea": "primera línea", "vistas mar": "vistas al mar"}


def _factor(columna):
    """Nombre del factor que se muestra en la ficha (agrupa columnas de la misma variable)."""
    n = _nombre(columna)
    if n.startswith("Ubicación"):
        return "Ubicación exacta"
    if n.startswith("Texto: "):
        clave = n[7:]
        return f"El anuncio menciona «{PALABRAS.get(clave, clave)}»"
    return n


def contribuciones(recalcular=False):
    """Contribuciones SHAP (en logaritmo del precio) de cada vivienda, agrupadas por variable.

    Cada vivienda se explica con el mismo modelo que hizo la predicción que muestra el mapa:
    - prueba: el LightGBM del modelo final;
    - entrenamiento: el LightGBM de la partición de validación cruzada que la predijo, que se
      vuelve a entrenar con los mismos datos e hiperparámetros (reproduce la predicción exacta).
    La corrección por texto (embeddings) se añade como un factor más. La suma de la referencia y de
    todas las contribuciones es exactamente el logaritmo del precio predicho.
    Tarda alrededor de un minuto; el resultado se guarda en EXPLICACIONES y se reutiliza mientras
    las predicciones no cambien.
    """
    oof_csv = os.path.join(SALIDA, "predicciones_oof.csv")
    if (not recalcular and os.path.exists(EXPLICACIONES)
            and os.path.getmtime(EXPLICACIONES) > os.path.getmtime(oof_csv)):
        return pd.read_csv(EXPLICACIONES, dtype={"id_anuncio": str}, encoding="utf-8-sig")

    import joblib
    from modelado import CV, MODELOS_DIR
    from modelo_final import MODELO_TABULAR, cargar_conjuntos, parametros
    from redes_neuronales import construir

    print("Calculando las explicaciones SHAP de cada vivienda (≈1 min)...", flush=True)
    X_train, X_test, y_train, _, ctx, ctx_train = cargar_conjuntos()[:6]
    oof = pd.read_csv(oof_csv, dtype={"id_anuncio": str})
    prueba = pd.read_csv(os.path.join(SALIDA, "predicciones_prueba.csv"), dtype={"id_anuncio": str})
    assert (oof["id_anuncio"].values == ctx_train["id_anuncio"].values).all()
    assert (prueba["id_anuncio"].values == ctx["id_anuncio"].values).all()

    params = parametros()
    c_train = np.zeros((len(X_train), X_train.shape[1] + 1))
    for a, b in CV.split(X_train):
        m = construir(MODELO_TABULAR, params).fit(X_train.iloc[a], y_train.iloc[a])
        c_train[b] = m.predict(X_train.iloc[b], pred_contrib=True)
    guardado = joblib.load(os.path.join(MODELOS_DIR, "modelo_final.joblib"))
    c_test = guardado["modelo"].base_.predict(X_test[guardado["columnas"]], pred_contrib=True)

    # Comprobación: referencia + contribuciones = predicción sin texto
    assert np.allclose(c_train.sum(1), oof["oof_tabular"].values, atol=1e-6)
    assert np.allclose(c_test.sum(1), np.log(prueba["pred_tabular"].values), atol=1e-6)

    columnas = list(X_train.columns) + ["referencia"]
    filas = pd.DataFrame(np.vstack([c_train, c_test]), columns=columnas)
    grupos = {c: (c if c == "referencia" else _factor(c)) for c in columnas}
    filas = filas.T.groupby(grupos).sum().T
    filas[TEXTO_SEMANTICO] = np.concatenate([oof["oof_final"] - oof["oof_tabular"],
                                             prueba["correccion_texto_log"]])
    filas.insert(0, "id_anuncio", np.concatenate([oof["id_anuncio"], prueba["id_anuncio"]]))
    filas.to_csv(EXPLICACIONES, index=False, encoding="utf-8-sig")
    return filas


def explicacion(fila, nombres):
    """[referencia en €, resto en %, [[índice del factor, efecto en %], ...]] de una vivienda."""
    efectos = fila.drop(["id_anuncio", "referencia"]).astype(float)
    principales = efectos.abs().sort_values(ascending=False).index[:N_FACTORES]
    resto = efectos.drop(principales).sum()
    return [int(round(np.exp(fila["referencia"]), -3)), round(float(np.expm1(resto) * 100), 1),
            [[nombres.index(f), round(float(np.expm1(efectos[f]) * 100), 1)] for f in principales]]


def cargar():
    datos = pd.read_csv(DATOS, encoding="utf-8-sig", low_memory=False, dtype={"id_anuncio": str})
    with open(os.path.join(SALIDA, "cuantiles_conformales.json"), encoding="utf-8") as f:
        cuantiles = json.load(f)

    prueba = pd.read_csv(os.path.join(SALIDA, "predicciones_prueba.csv"), dtype={"id_anuncio": str})
    prueba = prueba[["id_anuncio", "pred_final", "inf_80", "sup_80"]].assign(conjunto="prueba")

    oof = pd.read_csv(os.path.join(SALIDA, "predicciones_oof.csv"), dtype={"id_anuncio": str})
    lo, hi = intervalo(oof["oof_final"].values, grupo_vivienda(oof["tipo_vivienda"]), cuantiles, 0.80)
    oof = pd.DataFrame({"id_anuncio": oof["id_anuncio"], "pred_final": np.exp(oof["oof_final"]),
                        "inf_80": lo, "sup_80": hi, "conjunto": "entrenamiento"})

    pred = pd.concat([oof, prueba], ignore_index=True)
    df = datos.merge(pred, on="id_anuncio", how="inner")
    return df.dropna(subset=["latitud", "longitud"])


def precio_vecinas(df, k=N_VECINAS):
    """Precio mediano de las k viviendas más cercanas a cada una (sin contarse a sí misma).

    Se calcula con las coordenadas reales, antes de desplazarlas para la versión pública,
    y solo se publica la mediana de k viviendas, no el precio de ninguna en concreto.
    """
    from sklearn.neighbors import BallTree
    coords = np.radians(df[["latitud", "longitud"]].to_numpy())
    _, idx = BallTree(coords, metric="haversine").query(coords, k=k + 1)
    precios = df["precio_eur"].to_numpy()
    return np.median(precios[idx[:, 1:]], axis=1)


def anonimizar(df, semilla=42):
    """Coordenadas a una cuadrícula de ~1 km con un desplazamiento aleatorio dentro de la celda,
    y sin título ni enlace: la vivienda no se puede localizar ni enlazar con el anuncio original."""
    rng = np.random.default_rng(semilla)
    df = df.copy()
    for c in ["latitud", "longitud"]:
        celda = np.floor(df[c] / CELDA_GRADOS) * CELDA_GRADOS
        df[c] = (celda + rng.uniform(0, CELDA_GRADOS, len(df))).round(4)
    df["titulo"], df["enlace"] = np.nan, np.nan
    return df


def registros(df):
    """Lista compacta de viviendas para incrustar en el HTML."""
    def num(v, dec=0):
        return None if pd.isna(v) else (round(float(v), dec) if dec else int(round(float(v))))

    salida = []
    for r in df.itertuples(index=False):
        salida.append([
            round(r.latitud, 5), round(r.longitud, 5),            # 0, 1
            r.provincia, r.municipio_ine, r.tipo_vivienda,       # 2, 3, 4
            num(r.superficie_m2), num(r.habitaciones), num(r.banos),  # 5, 6, 7
            num(r.precio_eur), num(r.pred_final),                # 8, 9
            num(r.inf_80), num(r.sup_80),                        # 10, 11
            1 if r.conjunto == "prueba" else 0,                  # 12
            r.estado, str(r.titulo)[:120] if pd.notna(r.titulo) else "",  # 13, 14
            r.enlace if isinstance(r.enlace, str) else "",       # 15
            r.explicacion,                                       # 16
            int(round(r.vecinas, -3)),                           # 17
        ])
    return salida


PLANTILLA = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Mapa de predicciones · Precio de la vivienda en Andalucía</title>
<meta name="theme-color" content="#FFFFFF">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' fill='%2373EDFF'/><path d='M7 17l9-8 9 8v8H7z' fill='%23000078'/></svg>">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
@font-face{font-family:"Barlow";font-weight:400;font-display:swap;src:url(__FUENTES__/barlow-latin-400-normal.woff2) format("woff2")}
@font-face{font-family:"Barlow";font-weight:600;font-display:swap;src:url(__FUENTES__/barlow-latin-600-normal.woff2) format("woff2")}
@font-face{font-family:"Barlow";font-weight:700;font-display:swap;src:url(__FUENTES__/barlow-latin-700-normal.woff2) format("woff2")}
:root{--uoc:#000078;--cian:#73EDFF;--cian-suave:#DDFAFF;--fondo:#F6F5F2;--borde:#E4E1DA;--linea:#EEECE7;
  --cuerpo:#2B2B5E;--suave:#5C5C85;--tenue:#8A8AA6;--barra:56px}
*{box-sizing:border-box}
html,body{margin:0;height:100%;font:15px/1.45 "Barlow",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
  color:var(--cuerpo);font-variant-numeric:tabular-nums;-webkit-text-size-adjust:100%}
button,input,select{font:inherit;color:inherit}
a{color:var(--uoc)}

/* Barra superior */
.barra-sup{position:fixed;top:0;left:0;right:0;height:var(--barra);z-index:1100;background:#fff;border-bottom:1px solid var(--borde);
  display:flex;align-items:center;gap:14px;padding:0 20px}
.marca{display:flex;align-items:center;gap:10px;text-decoration:none;color:var(--uoc);font-weight:700;font-size:16px;white-space:nowrap}
.marca i{width:22px;height:22px;background:var(--cian);clip-path:polygon(0 0,100% 0,100% 100%,35% 100%);flex:none}
.marca small{font-weight:600;color:var(--suave);font-size:15px}
.barra-sup nav{margin-left:auto;display:flex;gap:8px}
.barra-sup nav a{text-decoration:none;font-weight:700;font-size:14px;padding:8px 14px;border-radius:2px;white-space:nowrap}
.barra-sup nav a.prim{background:var(--uoc);color:#fff}
.barra-sup nav a.sec{border:2px solid var(--uoc);color:var(--uoc);padding:6px 12px}

#mapa{position:fixed;top:var(--barra);left:0;right:0;bottom:0;background:#E9E9E6}
.base-color{filter:saturate(.72) brightness(1.03)}

/* Panel lateral */
.panel{position:absolute;z-index:1000;top:calc(var(--barra) + 16px);left:16px;width:350px;max-height:calc(100% - var(--barra) - 32px);
  overflow:auto;background:#fff;border:1px solid var(--borde);border-radius:4px;box-shadow:0 4px 24px rgba(0,0,60,.10);overscroll-behavior:contain}
.panel .cabeza{padding:18px 20px 14px;border-bottom:1px solid var(--linea)}
.panel h1{font-size:21px;line-height:1.15;margin:0 0 6px;color:var(--uoc);letter-spacing:-.01em}
.panel .sub{font-size:14px;color:var(--suave);margin:0}
.bloque{padding:14px 20px 16px;border-bottom:1px solid var(--linea)}
.bloque:last-child{border-bottom:0}
.titulo-bloque{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--suave);margin:0 0 10px;display:flex;justify-content:space-between;align-items:baseline}
.titulo-bloque button{border:0;background:none;color:var(--uoc);font-size:12px;font-weight:700;cursor:pointer;padding:0;text-transform:none;letter-spacing:0}

/* Buscador */
.buscador{position:relative}
.buscador input{width:100%;padding:10px 12px 10px 36px;border:1px solid var(--borde);border-radius:2px;background:var(--fondo);font-size:15px;outline:none}
.buscador input:focus{border-color:var(--uoc);background:#fff;box-shadow:0 0 0 3px var(--cian-suave)}
.buscador svg{position:absolute;left:11px;top:50%;transform:translateY(-50%);width:16px;height:16px;color:var(--tenue);pointer-events:none}
.sugerencias{position:absolute;left:0;right:0;top:calc(100% + 4px);background:#fff;border:1px solid var(--borde);box-shadow:0 8px 24px rgba(0,0,60,.12);
  list-style:none;margin:0;padding:4px 0;z-index:5;max-height:260px;overflow:auto}
.sugerencias:empty{display:none}
.sugerencias li{padding:8px 12px;cursor:pointer;display:flex;justify-content:space-between;gap:10px;font-size:14.5px}
.sugerencias li small{color:var(--tenue)}
.sugerencias li.activa,.sugerencias li:hover{background:var(--cian-suave);color:var(--uoc)}

/* Segmentados */
.seg{display:flex;border:2px solid var(--uoc);border-radius:2px;overflow:hidden}
.seg button{flex:1;border:0;background:#fff;color:var(--uoc);font-weight:700;font-size:14px;padding:8px 4px;cursor:pointer;border-right:1px solid var(--uoc)}
.seg button:last-child{border-right:0}
.seg button.activo{background:var(--uoc);color:#fff}
.seg.fino{border-width:1px;border-color:var(--borde)}
.seg.fino button{font-weight:600;color:var(--suave);border-right-color:var(--borde);padding:7px 4px}
.seg.fino button.activo{background:var(--cian-suave);color:var(--uoc)}

/* Leyenda */
.reparto{display:flex;height:10px;gap:2px;margin:14px 0 10px}
.reparto div{transition:flex .25s}
.leyenda{display:flex;flex-direction:column;gap:2px}
.cat{display:grid;grid-template-columns:14px 1fr auto 48px;align-items:center;gap:10px;padding:6px 6px;margin:0 -6px;border-radius:2px;
  cursor:pointer;border:0;background:none;text-align:left;font-size:14.5px}
.cat:hover{background:var(--fondo)}
.cat .p{width:12px;height:12px;border-radius:50%;box-shadow:0 0 0 1px rgba(0,0,60,.25) inset}
.cat .n{color:var(--tenue);font-size:13px}
.cat b{text-align:right;color:var(--uoc)}
.cat.apagado{opacity:.38}
.cat.apagado .p{background:transparent!important;box-shadow:0 0 0 1.5px var(--tenue) inset}
.ayuda{font-size:13px;color:var(--tenue);margin:8px 0 0;line-height:1.4}

/* Resumen */
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.kpi{background:var(--fondo);border-left:3px solid var(--cian);padding:9px 11px}
.kpi b{display:block;font-size:22px;color:var(--uoc);line-height:1.15;letter-spacing:-.01em}
.kpi span{font-size:13px;color:var(--suave);line-height:1.25;display:block}
.kpis-nota{font-size:13px;color:var(--suave);margin-top:8px}

/* Filtros */
.campo{margin-bottom:12px}
.campo:last-child{margin-bottom:0}
.campo label{display:block;font-size:13.5px;font-weight:600;color:var(--cuerpo);margin-bottom:5px}
select{width:100%;padding:9px 10px;border:1px solid var(--borde);border-radius:2px;background:#fff;font-size:15px;appearance:none;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%23000078' stroke-width='2'/%3E%3C/svg%3E");
  background-repeat:no-repeat;background-position:right 12px center;background-size:12px}
select:focus{outline:none;border-color:var(--uoc);box-shadow:0 0 0 3px var(--cian-suave)}
.nota{font-size:13px;color:var(--tenue);line-height:1.45}

/* Cabecera compacta del móvil */
.asa,.compacto{display:none}

/* Ficha (popup) */
.leaflet-popup-content-wrapper{border-radius:4px;box-shadow:0 8px 30px rgba(0,0,60,.22);padding:0}
.leaflet-popup-content{margin:0;width:300px!important;font:inherit}
.leaflet-popup-tip{box-shadow:none}
.leaflet-container a.leaflet-popup-close-button{top:10px;right:10px;color:var(--suave);font-size:22px;width:24px;height:24px}
.ficha{padding:16px 18px 14px}
.f-cab{padding-right:22px;margin-bottom:10px}
.f-det{display:grid;grid-template-columns:1fr 1fr;gap:6px 10px;margin:0 0 14px;padding:8px 0;border-top:1px solid var(--linea);border-bottom:1px solid var(--linea)}
.f-det div{min-width:0}
.f-det span{display:block;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--suave)}
.f-det b{font-size:15px;color:var(--cuerpo);font-weight:600}
.f-zona{display:flex;justify-content:space-between;gap:8px;font-size:13px;color:var(--suave);margin:-8px 0 14px}
.f-zona b{color:var(--cuerpo);white-space:nowrap}
.f-mun{font-size:19px;font-weight:700;color:var(--uoc);line-height:1.15}
.f-prov{font-size:14px;color:var(--suave)}
.f-precios{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--linea);border:1px solid var(--linea);margin-bottom:14px}
.f-precios div{background:#fff;padding:8px 10px}
.f-precios span{display:block;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--suave)}
.f-precios b{font-size:19px;color:var(--uoc);white-space:nowrap}
.f-err{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:-4px 0 14px;font-size:14px}
.insignia{font-weight:700;font-size:13.5px;padding:3px 9px;border-radius:2px;white-space:nowrap}
.regla{position:relative;height:34px;margin:4px 6px 0}
.regla .eje{position:absolute;left:0;right:0;top:16px;height:2px;background:var(--linea)}
.regla .int{position:absolute;top:10px;height:14px;background:var(--cian-suave);border:1px solid #9BE6F2}
.regla .real{position:absolute;top:4px;width:3px;height:26px;background:var(--uoc);transform:translateX(-50%)}
.regla .pred{position:absolute;top:17px;width:13px;height:13px;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 2px #fff}
.regla-et{position:relative;height:18px;font-size:12.5px;color:var(--suave);margin:2px 6px 0}
.regla-et span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.regla-ley{display:flex;gap:14px;font-size:12.5px;color:var(--suave);margin:8px 0 12px;flex-wrap:wrap}
.regla-ley span{display:inline-flex;align-items:center;gap:5px}
.regla-ley i{display:inline-block}
.porque{border-top:1px solid var(--linea);margin:2px -18px 12px;padding:12px 18px 0}
.w-tit{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--suave);margin-bottom:8px}
.w-ref{display:flex;justify-content:space-between;gap:12px;font-size:14px;padding:4px 0}
.w-ref b{color:var(--uoc)}
.w-total{border-top:2px solid var(--uoc);margin-top:6px;padding-top:6px}
.w-filas{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(50px,.9fr) auto;align-items:center;gap:5px 10px;font-size:13.5px}
.w-et{line-height:1.2}
.w-pista{position:relative;height:12px}
.w-cero{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--tenue)}
.w-barra{position:absolute;top:1px;bottom:1px;background:#3D3DC2;border-radius:2px}
.w-filas b{text-align:right;color:var(--uoc);white-space:nowrap}
.w-resto{color:var(--tenue)!important}
i.w-barra.w-resto{background:#C9CAD6}
.w-nota{font-size:12px;color:var(--tenue);margin:6px 0 0;line-height:1.35}
.chips{display:flex;flex-wrap:wrap;gap:5px}
.chips span{font-size:13px;background:var(--fondo);padding:2px 8px;border-radius:2px;color:var(--cuerpo)}
.f-tit{font-size:13px;color:var(--suave);margin:10px 0 0}
.f-enlace{display:inline-block;margin-top:8px;font-weight:700;font-size:14px}

.leaflet-control-zoom a{color:var(--uoc)!important;border-radius:2px!important}
.leaflet-bar{border:1px solid var(--borde)!important;box-shadow:0 2px 8px rgba(0,0,60,.08)!important;border-radius:2px!important}
.leaflet-control-attribution{font-size:10.5px}

/* Móvil: el panel es una hoja inferior plegable */
@media (max-width:700px){
  :root{--barra:52px}
  .barra-sup{padding:0 14px;gap:10px}
  .marca small{display:none}
  .barra-sup nav a.sec{display:none}
  .barra-sup nav a.prim{padding:7px 12px;font-size:13.5px}
  .panel{top:auto;left:0;right:0;bottom:0;width:auto;max-height:78%;border-radius:12px 12px 0 0;border-width:1px 0 0;
    box-shadow:0 -6px 24px rgba(0,0,60,.14);padding-bottom:env(safe-area-inset-bottom)}
  .asa{display:block;width:40px;height:4px;border-radius:2px;background:var(--borde);margin:8px auto 0}
  .compacto{display:grid;grid-template-columns:1fr auto;align-items:center;gap:6px 12px;padding:8px 16px 12px}
  .compacto .linea1{font-size:15px;color:var(--uoc);font-weight:700}
  .compacto .linea1 span{font-weight:400;color:var(--suave)}
  .compacto .reparto{grid-column:1/-1;margin:2px 0 0;height:8px}
  #abrir{border:2px solid var(--uoc);background:#fff;color:var(--uoc);font-weight:700;font-size:14px;padding:6px 12px;border-radius:2px}
  .panel.abierto #abrir{background:var(--uoc);color:#fff}
  .panel:not(.abierto) .contenido{display:none}
  .panel .cabeza{display:none}
  .bloque{padding:12px 16px 14px}
  .buscador input,select{font-size:16px}
  .leaflet-control-zoom{display:none}
  .leaflet-popup-content{width:min(300px,calc(100vw - 60px))!important}
}
</style>
</head>
<body>
<header class="barra-sup">
  <a class="marca" href="__PANEL__"><i></i>Mapa de predicciones<small>· TFM UOC</small></a>
  <nav>__ENLACES__</nav>
</header>
<div id="mapa" role="application" aria-label="Mapa de las viviendas"></div>

<aside class="panel" id="panel">
  <div class="asa"></div>
  <div class="compacto">
    <div class="linea1" id="mini"></div>
    <button id="abrir" aria-expanded="false">Opciones</button>
    <div class="reparto" id="reparto-mini"></div>
  </div>
  <div class="cabeza">
    <h1>Precio real frente a precio predicho</h1>
    <p class="sub">Cada punto es una vivienda de la muestra. Todas las predicciones son fuera de muestra: el modelo no había visto esa vivienda al predecirla.</p>
  </div>
  <div class="contenido">
    <div class="bloque">
      <div class="buscador">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/></svg>
        <input id="buscar" type="search" placeholder="Buscar un municipio" autocomplete="off" aria-label="Buscar un municipio">
        <ul class="sugerencias" id="sugerencias" role="listbox"></ul>
      </div>
    </div>
    <div class="bloque">
      <div class="titulo-bloque">Colorear por</div>
      <div class="seg" id="modo">
        <button data-m="precision" class="activo">Precisión</button>
        <button data-m="intervalo">Intervalo</button>
        <button data-m="direccion">Dirección</button>
      </div>
      <div class="reparto" id="reparto"></div>
      <div class="leyenda" id="leyenda"></div>
      <p class="ayuda" id="ayuda"></p>
    </div>
    <div class="bloque">
      <div class="titulo-bloque">Viviendas visibles</div>
      <div class="kpis" id="kpis"></div>
      <div class="kpis-nota" id="kpis-nota"></div>
    </div>
    <div class="bloque">
      <div class="titulo-bloque">Filtros <button id="limpiar" hidden>Quitar filtros</button></div>
      <div class="campo"><label for="f-prov">Provincia</label><select id="f-prov"></select></div>
      <div class="campo"><label for="f-tipo">Tipo de vivienda</label><select id="f-tipo"></select></div>
      <div class="campo"><label>Mapa base</label>
        <div class="seg fino" id="f-base"><button data-b="color" class="activo">Color</button><button data-b="gris">Gris</button><button data-b="satelite">Satélite</button></div>
      </div>
      <div class="campo"><label>Conjunto</label>
        <div class="seg fino" id="f-conj"><button data-v="todos" class="activo">Todos</button><button data-v="1">Prueba</button><button data-v="0">Entrenamiento</button></div>
      </div>
    </div>
    <div class="bloque nota">Modelo final: LightGBM con variables de texto, geografía y renta, más una corrección por el texto del anuncio. En el conjunto de prueba, la predicción de un modelo entrenado sin esas viviendas; en el de entrenamiento, la de validación cruzada. La mediana de la zona es el precio mediano de las __NVECINAS__ viviendas más cercanas.__NOTA__</div>
  </div>
</aside>

<script>
const D = __DATOS__;
const FACTORES = __FACTORES__;
const T = __TRAMOS__;   // [10 %, 20 %, 35 %]
const UMBRAL = __UMBRAL__;
const N_VECINAS = __NVECINAS__;

/* ---------- Formato ---------- */
function num(v, d = 0) {
  if (v == null || isNaN(v)) return "—";
  const p = Math.abs(v).toFixed(d).split(".");
  p[0] = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  return (v < 0 ? "−" : "") + p.join(",");
}
const eur = v => num(v) + " €";
const pc = (v, d = 1) => num(v * 100, d) + " %";
const sg = v => (v > 0 ? "+" : "") + pc(v);
const $ = id => document.getElementById(id);
const sinTilde = s => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const mediana = a => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const err = v => v[9] / v[8] - 1;
const dentro = v => v[8] >= v[10] && v[8] <= v[11];

/* ---------- Modos de color ---------- */
// Precisión: tramos de error absoluto; los colores van del azul (preciso) al rojo anaranjado (error grande)
const MODOS = {
  precision: {
    cats: [
      {et: `Error menor del ${num(T[0] * 100)} %`, c: "#1A1A8C", txt: "#fff"},
      {et: `Entre el ${num(T[0] * 100)} y el ${num(T[1] * 100)} %`, c: "#5C6BE0", txt: "#fff"},
      {et: `Entre el ${num(T[1] * 100)} y el ${num(T[2] * 100)} %`, c: "#E9A23B", txt: "#000078"},
      {et: `Más del ${num(T[2] * 100)} %`, c: "#CC3D1A", txt: "#fff"}],
    cat: v => { const a = Math.abs(err(v)); return a < T[0] ? 0 : a < T[1] ? 1 : a < T[2] ? 2 : 3; },
    ayuda: "Diferencia entre el precio predicho y el real, en valor absoluto. Toca una categoría para ocultarla."
  },
  intervalo: {
    cats: [
      {et: "Precio real dentro del intervalo", c: "#3D3DC2", txt: "#fff"},
      {et: "Fuera del intervalo", c: "#CC3D1A", txt: "#fff"}],
    cat: v => dentro(v) ? 0 : 1,
    ayuda: "Intervalo de predicción del 80 %: por construcción, se espera que el precio real caiga dentro en 8 de cada 10 viviendas."
  },
  direccion: {
    cats: [
      {et: `Infravalorada (más de un ${num(UMBRAL * 100)} % por debajo)`, c: "#3D3DC2", txt: "#fff"},
      {et: `Error menor del ${num(UMBRAL * 100)} %`, c: "#B4B7C6", txt: "#000078"},
      {et: `Sobrestimada (más de un ${num(UMBRAL * 100)} % por encima)`, c: "#E0662A", txt: "#fff"}],
    cat: v => { const e = err(v); return e < -UMBRAL ? 0 : e > UMBRAL ? 2 : 1; },
    ayuda: "Si el modelo predice por encima o por debajo del precio real del anuncio."
  }
};
let modo = "precision";
let ocultas = new Set();

/* ---------- Mapa ---------- */
const movil = () => matchMedia("(max-width: 700px)").matches;
const tactil = matchMedia("(pointer: coarse)").matches;
const mapa = L.map("mapa", {renderer: L.canvas({tolerance: tactil ? 10 : 3}), zoomControl: false, preferCanvas: true, zoomSnap: 0.25}).setView([37.35, -4.6], 8);
L.control.zoom({position: "topright"}).addTo(mapa);
// Mapas base sin clave de API: OpenStreetMap (en color, algo desaturado para que destaquen los puntos),
// gris claro de Esri y ortofoto de Esri con nombres de lugares
const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/";
const AT_ESRI = "Mapa base &copy; Esri, HERE, Garmin, &copy; colaboradores de OpenStreetMap";
mapa.createPane("etiquetas"); mapa.getPane("etiquetas").style.zIndex = 650; mapa.getPane("etiquetas").style.pointerEvents = "none";
const BASES = {
  color: {capas: [L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {maxZoom: 18, className: "base-color",
    attribution: "&copy; colaboradores de <a href=\"https://www.openstreetmap.org/copyright\" target=\"_blank\">OpenStreetMap</a>"})], borde: "rgba(0,0,60,.45)"},
  gris: {capas: [L.tileLayer(ESRI + "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {maxZoom: 16, attribution: AT_ESRI}),
    L.tileLayer(ESRI + "Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", {pane: "etiquetas", maxZoom: 16})], borde: "rgba(0,0,60,.35)"},
  satelite: {capas: [L.tileLayer(ESRI + "World_Imagery/MapServer/tile/{z}/{y}/{x}", {maxZoom: 18, attribution: "Imágenes &copy; Esri, Maxar, Earthstar Geographics"}),
    L.tileLayer(ESRI + "Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}", {pane: "etiquetas", maxZoom: 18})], borde: "#fff"}
};
let base = "color";
function ponerBase(b) {
  BASES[base].capas.forEach(c => mapa.removeLayer(c));
  base = b; BASES[b].capas.forEach(c => c.addTo(mapa));
  if (typeof puntos !== "undefined") puntos.forEach(p => p.setStyle({color: BASES[b].borde}));
  document.querySelectorAll("#f-base button").forEach(x => x.classList.toggle("activo", x.dataset.b === b));
}
BASES.color.capas.forEach(c => c.addTo(mapa));

const panel = $("panel"), abrir = $("abrir");
function desplegar(a) { panel.classList.toggle("abierto", a); abrir.textContent = a ? "Cerrar" : "Opciones"; abrir.setAttribute("aria-expanded", a); }
abrir.onclick = () => desplegar(!panel.classList.contains("abierto"));
const margen = () => movil()
  ? {paddingTopLeft: [20, 20], paddingBottomRight: [20, panel.offsetHeight + 20]}
  : {paddingTopLeft: [panel.offsetWidth + 40, 30], paddingBottomRight: [40, 30]};

/* ---------- Por qué este precio (SHAP) ---------- */
function porque([ref, resto, fs], pred) {
  const filas = fs.map(([i, p]) => ({et: FACTORES[i], p})).concat([{et: "Resto de variables", p: resto, resto: true}]);
  const m = Math.max(...filas.map(f => Math.abs(f.p)), 1);
  const fila = f => {
    const w = Math.abs(f.p) / m * 50;
    return `<span class="w-et ${f.resto ? "w-resto" : ""}">${f.et}</span>
      <span class="w-pista"><i class="w-cero"></i><i class="w-barra ${f.resto ? "w-resto" : ""}" style="${f.p >= 0 ? "left:50%" : `left:${50 - w}%`};width:${Math.max(w, .8)}%"></i></span>
      <b class="${f.resto ? "w-resto" : ""}">${sg(f.p / 100)}</b>`;
  };
  return `<div class="porque">
    <div class="w-tit">¿Por qué este precio?</div>
    <div class="w-ref"><span>Precio típico de la muestra</span><b>${eur(ref)}</b></div>
    <div class="w-filas">${filas.map(fila).join("")}</div>
    <div class="w-ref w-total"><span>Precio predicho</span><b>${eur(pred)}</b></div>
  </div>`;
}

/* ---------- Ficha de la vivienda ---------- */
function ficha(v) {
  const [, , prov, mun, tipo, sup, hab, ban, real, pred, lo, hi, prueba, estado, titulo, enlace, expl, vecinas] = v;
  const e = err(v), cp = MODOS.precision.cats[MODOS.precision.cat(v)];
  const a0 = Math.min(lo, real, pred), b0 = Math.max(hi, real, pred), h = (b0 - a0) * 0.12 || 1;
  const min = a0 - h, max = b0 + h, r = max - min;
  const x = p => ((p - min) / r * 100).toFixed(1) + "%";
  const det = [["Superficie", sup ? `${num(sup)} m²` : null], ["Habitaciones", hab], ["Baños", ban],
    ["Estado", estado && estado !== "Desconocido" ? estado : null]].filter(([, x]) => x != null);
  return `<div class="ficha">
    <div class="f-cab"><div class="f-mun">${mun}</div><div class="f-prov">${prov} · ${tipo[0].toUpperCase() + tipo.slice(1)}</div></div>
    <div class="f-det">${det.map(([k, x]) => `<div><span>${k}</span><b>${x}</b></div>`).join("")}</div>
    <div class="f-precios"><div><span>Precio real</span><b>${eur(real)}</b></div><div><span>Predicho</span><b>${eur(pred)}</b></div></div>
    ${vecinas ? `<div class="f-zona"><span title="Precio mediano de las ${N_VECINAS} viviendas más cercanas">Mediana de la zona</span><b>${eur(vecinas)}</b></div>` : ""}
    <div class="f-err"><span>Diferencia de la predicción</span><span class="insignia" style="background:${cp.c};color:${cp.txt}">${sg(e)}</span></div>
    <div class="regla"><div class="eje"></div>
      <div class="int" style="left:${x(lo)};width:calc(${x(hi)} - ${x(lo)})"></div>
      <div class="real" style="left:${x(real)}"></div>
      <div class="pred" style="left:${x(pred)};background:${cp.c}"></div></div>
    <div class="regla-et"><span style="left:${x(lo)}">${eur(lo)}</span><span style="left:${x(hi)}">${eur(hi)}</span></div>
    <div class="regla-ley"><span><i style="width:14px;height:9px;background:var(--cian-suave);border:1px solid #9BE6F2"></i>Intervalo 80 %</span>
      <span><i style="width:3px;height:12px;background:var(--uoc)"></i>Real${dentro(v) ? "" : " (fuera)"}</span>
      <span><i style="width:9px;height:9px;border-radius:50%;background:${cp.c}"></i>Predicho</span></div>
    ${expl ? porque(expl, pred) : ""}
    ${titulo ? `<p class="f-tit">${titulo.replace(/</g, "&lt;")}</p>` : ""}
    ${enlace ? `<a class="f-enlace" href="${enlace}" target="_blank" rel="noopener">Ver anuncio original ↗</a>` : ""}
  </div>`;
}

/* ---------- Puntos ---------- */
const capa = L.layerGroup().addTo(mapa);
const puntos = D.map(v => {
  const m = L.circleMarker([v[0], v[1]], {radius: 5, weight: 0.9, color: BASES[base].borde, fillOpacity: 0.92});
  m.bindPopup(() => ficha(v), {maxWidth: 320, minWidth: 0, maxHeight: Math.max(320, innerHeight - (movil() ? 330 : 200)), autoPanPaddingTopLeft: [16, 70], autoPanPaddingBottomRight: [16, movil() ? 200 : 16]});
  m.datos = v;
  return m;
});
function pintar() { const M = MODOS[modo]; puntos.forEach(p => { p.cat = M.cat(p.datos); p.setStyle({fillColor: M.cats[p.cat].c}); }); }

/* ---------- Filtros ---------- */
const filtro = {prov: "todas", tipo: "todos", conj: "todos"};
function opciones(id, valores, todo, etiqueta) {
  $(id).innerHTML = `<option value="${todo}">${etiqueta}</option>` + valores.map(([v, n]) => `<option value="${v}">${v[0].toUpperCase() + v.slice(1)} (${num(n)})</option>`).join("");
}
const cuenta = i => Object.entries(D.reduce((a, v) => (a[v[i]] = (a[v[i]] || 0) + 1, a), {}));
opciones("f-prov", cuenta(2).sort((a, b) => a[0].localeCompare(b[0], "es")), "todas", "Todas las provincias");
opciones("f-tipo", cuenta(4).sort((a, b) => b[1] - a[1]), "todos", "Todos los tipos");
const pasaFiltro = v => (filtro.prov === "todas" || v[2] === filtro.prov) && (filtro.tipo === "todos" || v[4] === filtro.tipo)
  && (filtro.conj === "todos" || String(v[12]) === filtro.conj);

function repartoHTML(n, total) {
  const M = MODOS[modo];
  return n.map((k, i) => `<div style="flex:${k};background:${M.cats[i].c};opacity:${ocultas.has(i) ? .25 : 1}" title="${M.cats[i].et}: ${pc(k / (total || 1))}"></div>`).join("");
}

function actualizar() {
  const M = MODOS[modo];
  const filt = puntos.filter(p => pasaFiltro(p.datos));
  capa.clearLayers();
  filt.forEach(p => { if (!ocultas.has(p.cat)) capa.addLayer(p); });
  // Leyenda: reparto de las viviendas filtradas (las categorías ocultas también cuentan)
  const n = M.cats.map(() => 0); filt.forEach(p => n[p.cat]++);
  const tot = filt.length;
  $("reparto").innerHTML = repartoHTML(n, tot);
  $("reparto-mini").innerHTML = repartoHTML(n, tot);
  $("leyenda").innerHTML = M.cats.map((c, i) => `<button class="cat ${ocultas.has(i) ? "apagado" : ""}" data-i="${i}" aria-pressed="${!ocultas.has(i)}">
    <span class="p" style="background:${c.c}"></span><span>${c.et}</span><span class="n">${num(n[i])}</span><b>${pc(n[i] / (tot || 1), 0)}</b></button>`).join("");
  $("ayuda").textContent = M.ayuda;
  // Resumen de las viviendas filtradas (no depende de las categorías ocultas)
  const d = filt.map(p => p.datos), ab = d.map(v => Math.abs(err(v)));
  const mdape = mediana(ab), en20 = ab.filter(a => a <= .2).length / (d.length || 1), cob = d.filter(dentro).length / (d.length || 1);
  const mae = d.reduce((s, v) => s + Math.abs(v[9] - v[8]), 0) / (d.length || 1);
  $("kpis").innerHTML = d.length ? [
    [num(d.length), "viviendas"], [pc(mdape), "error mediano"],
    [pc(en20, 0), "a menos de un 20 % del precio real"], [pc(cob, 0), "con el precio real dentro del intervalo"]]
    .map(([b, s]) => `<div class="kpi"><b>${b}</b><span>${s}</span></div>`).join("") : `<div class="kpi" style="grid-column:1/-1"><span>Sin viviendas con estos filtros</span></div>`;
  $("kpis-nota").innerHTML = d.length ? `Error absoluto medio: <b>${eur(mae)}</b> · precio mediano: <b>${eur(mediana(d.map(v => v[8])))}</b>.`
    + (filtro.conj === "todos" ? " Incluye el conjunto de prueba y la validación cruzada; las métricas del TFM son las del conjunto de prueba." : "") : "";
  $("mini").innerHTML = d.length ? `${num(d.length)} viviendas <span>· error mediano ${pc(mdape)}</span>` : "Sin viviendas";
  $("limpiar").hidden = filtro.prov === "todas" && filtro.tipo === "todos" && filtro.conj === "todos";
}

$("leyenda").onclick = e => {
  const b = e.target.closest(".cat"); if (!b) return;
  const i = +b.dataset.i;
  ocultas.has(i) ? ocultas.delete(i) : ocultas.add(i);
  if (ocultas.size === MODOS[modo].cats.length) ocultas.delete(i);   // nunca ocultar todas
  actualizar();
};
document.querySelectorAll("#modo button").forEach(b => b.onclick = () => {
  document.querySelectorAll("#modo button").forEach(x => x.classList.toggle("activo", x === b));
  modo = b.dataset.m; ocultas = new Set(); pintar(); actualizar();
});
function encuadrar() { const sel = puntos.filter(p => pasaFiltro(p.datos)); if (sel.length) mapa.fitBounds(L.latLngBounds(sel.map(m => m.getLatLng())), {...margen(), maxZoom: 12}); }
$("f-prov").onchange = e => { filtro.prov = e.target.value; actualizar(); if (movil()) desplegar(false); encuadrar(); };
$("f-tipo").onchange = e => { filtro.tipo = e.target.value; actualizar(); };
document.querySelectorAll("#f-conj button").forEach(b => b.onclick = () => {
  document.querySelectorAll("#f-conj button").forEach(x => x.classList.toggle("activo", x === b));
  filtro.conj = b.dataset.v; actualizar();
});
document.querySelectorAll("#f-base button").forEach(b => b.onclick = () => ponerBase(b.dataset.b));
$("limpiar").onclick = () => {
  Object.assign(filtro, {prov: "todas", tipo: "todos", conj: "todos"});
  $("f-prov").value = "todas"; $("f-tipo").value = "todos";
  document.querySelectorAll("#f-conj button").forEach(x => x.classList.toggle("activo", x.dataset.v === "todos"));
  actualizar(); encuadrar();
};

/* ---------- Buscador de municipios ---------- */
const MUNIS = Object.values(D.reduce((a, v) => { const k = v[3] + "|" + v[2]; (a[k] = a[k] || {mun: v[3], prov: v[2], n: 0, clave: sinTilde(v[3])}).n++; return a; }, {}))
  .sort((a, b) => b.n - a.n);
const busc = $("buscar"), sug = $("sugerencias");
let resultados = [], activa = 0;
function mostrarSug() {
  const q = sinTilde(busc.value.trim());
  resultados = q ? MUNIS.filter(m => m.clave.includes(q)).sort((a, b) => (b.clave.startsWith(q) - a.clave.startsWith(q)) || b.n - a.n).slice(0, 8) : [];
  activa = 0;
  sug.innerHTML = q && !resultados.length ? `<li style="cursor:default;color:var(--tenue)">Sin resultados en la muestra</li>`
    : resultados.map((m, i) => `<li role="option" data-i="${i}" class="${i === activa ? "activa" : ""}"><span>${m.mun} <small>${m.prov}</small></span><small>${num(m.n)}</small></li>`).join("");
}
function irA(m) {
  const sel = puntos.filter(p => p.datos[3] === m.mun && p.datos[2] === m.prov);
  busc.value = m.mun; sug.innerHTML = ""; busc.blur();
  if (movil()) desplegar(false);
  mapa.fitBounds(L.latLngBounds(sel.map(p => p.getLatLng())), {...margen(), maxZoom: 13});
}
busc.oninput = mostrarSug;
busc.onkeydown = e => {
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault(); if (!resultados.length) return;
    activa = (activa + (e.key === "ArrowDown" ? 1 : -1) + resultados.length) % resultados.length;
    [...sug.children].forEach((li, i) => li.classList.toggle("activa", i === activa));
  } else if (e.key === "Enter" && resultados.length) irA(resultados[activa]);
  else if (e.key === "Escape") sug.innerHTML = "";
};
sug.onmousedown = e => { const li = e.target.closest("li[data-i]"); if (li) { e.preventDefault(); irA(resultados[+li.dataset.i]); } };
busc.onblur = () => setTimeout(() => sug.innerHTML = "", 150);

/* ---------- Inicio ---------- */
pintar(); actualizar();
mapa.on("popupopen", () => { if (movil()) desplegar(false); });
mapa.fitBounds(L.latLngBounds(puntos.map(m => m.getLatLng())), margen());
addEventListener("resize", () => mapa.invalidateSize());
</script>
</body>
</html>
"""


def ip_local():
    """IP del ordenador en la red local (no envía nada: solo consulta la interfaz de salida)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def servir(puerto):
    """Sirve la carpeta del mapa en la red local hasta que se pulse Ctrl+C."""
    nombre = "/" + os.path.basename(FICHERO)

    class SoloMapa(http.server.SimpleHTTPRequestHandler):
        """Sirve únicamente el mapa: el resto de ficheros de la carpeta no son accesibles."""
        def __init__(self, *a, **k):
            super().__init__(*a, directory=SALIDA, **k)

        def do_GET(self):
            if self.path.split("?")[0] not in (nombre, "/"):
                self.send_error(404)
                return
            self.path = nombre
            super().do_GET()

    with http.server.ThreadingHTTPServer(("0.0.0.0", puerto), SoloMapa) as servidor:
        print(f"\nAbre en el móvil (misma wifi): http://{ip_local()}:{puerto}/{os.path.basename(FICHERO)}")
        print("Úsalo solo en una wifi de confianza (la de casa). Si no carga, permite Python en el firewall")
        print("de Windows para redes privadas. Ctrl+C para parar.")
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            print("Servidor detenido.")


def main():
    ap = argparse.ArgumentParser(description="Genera el mapa interactivo de las predicciones.")
    ap.add_argument("--servir", action="store_true", help="servir el mapa en la red local para verlo en el móvil")
    ap.add_argument("--puerto", type=int, default=8000)
    ap.add_argument("--publico", action="store_true", help="versión anonimizada para GitHub Pages (docs/mapa.html)")
    ap.add_argument("--recalcular", action="store_true", help="recalcular las explicaciones SHAP aunque haya caché")
    args = ap.parse_args()
    df = cargar()
    contrib = contribuciones(args.recalcular)
    nombres = sorted(c for c in contrib.columns if c not in ("id_anuncio", "referencia"))
    expl = {f["id_anuncio"]: explicacion(f, nombres) for _, f in contrib.iterrows()}
    df["explicacion"] = df["id_anuncio"].map(expl)
    df["vecinas"] = precio_vecinas(df)
    fichero, nota = FICHERO, ""
    if args.publico:
        df, fichero = anonimizar(df), FICHERO_PUBLICO
        nota = (" Las ubicaciones son aproximadas (±1 km) y no se incluye ningún dato que identifique el anuncio. "
                f'<a href="{REPO}" target="_blank" rel="noopener">Código del proyecto</a>.')
        os.makedirs(os.path.dirname(fichero), exist_ok=True)
    # Rutas relativas al propio HTML: tipografía y panel de resultados (docs/)
    carpeta = os.path.dirname(fichero)
    fuentes = os.path.relpath(FUENTES, carpeta).replace(os.sep, "/")
    panel = os.path.relpath(os.path.join(RAIZ, "docs", "index.html"), carpeta).replace(os.sep, "/")
    panel = "./" if panel == "index.html" else panel
    enlaces = (f'<a class="sec" href="{REPO}" target="_blank" rel="noopener">Código</a>'
               f'<a class="prim" href="{panel}">← Panel de resultados</a>')
    html = (PLANTILLA.replace("__DATOS__", json.dumps(registros(df), ensure_ascii=False, separators=(",", ":")))
                     .replace("__FACTORES__", json.dumps(nombres, ensure_ascii=False))
                     .replace("__TRAMOS__", json.dumps(TRAMOS)).replace("__UMBRAL__", str(UMBRAL_ACIERTO))
                     .replace("__NVECINAS__", str(N_VECINAS))
                     .replace("__NOTA__", nota).replace("__FUENTES__", fuentes)
                     .replace("__PANEL__", panel).replace("__ENLACES__", enlaces))
    with open(fichero, "w", encoding="utf-8") as f:
        f.write(html)
    n_prueba = int((df["conjunto"] == "prueba").sum())
    print(f"Mapa con {len(df):,} viviendas ({n_prueba:,} de prueba) guardado en {fichero}")
    print("Ábrelo con el navegador (necesita conexión para el mapa base).")
    if args.servir and not args.publico:
        servir(args.puerto)


if __name__ == "__main__":
    main()
