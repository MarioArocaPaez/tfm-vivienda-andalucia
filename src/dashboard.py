"""
Panel resumen del TFM (dashboard) para publicar junto al mapa en GitHub Pages.

Reúne en una sola página los resultados clave del trabajo: datos, comparación de
modelos, mejora conseguida, variables más influyentes, fiabilidad de las
predicciones y diferencias territoriales. Todas las cifras se calculan aquí a
partir de los resultados guardados por los scripts (nada se escribe a mano), y solo
se publican agregados: ningún anuncio individual.

Uso, desde la raíz del repositorio (después de modelo_final.py):
    python src/dashboard.py

Salida:
    docs/index.html   (el mapa anonimizado se publica en docs/mapa.html)

Estilo inspirado en la identidad visual de la UOC (azul oscuro #000078 y azul claro
#73EDFF). La tipografía Barlow (licencia SIL OFL) se sirve desde docs/fuentes/.
"""

import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelado import MODELOS_DIR, RESULTADOS, metricas  # noqa: E402
from modelo_final import SALIDA as DIR_FINAL  # noqa: E402
from modelo_final import cargar_conjuntos, grupo_vivienda  # noqa: E402
from preprocesado import DATOS, PROCESADO  # noqa: E402
from predecir import _nombre  # noqa: E402

warnings.filterwarnings("ignore")
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FICHERO = os.path.join(RAIZ, "docs", "index.html")
AMPLIADO = os.path.join(RESULTADOS, "texto_geo_renta")
NOMBRES_MODELO = {"lineal": "Regresión lineal", "random_forest": "Random Forest", "xgboost": "XGBoost",
                  "lightgbm": "LightGBM", "catboost": "CatBoost"}
ORDEN_MODELOS = ["lineal", "random_forest", "xgboost", "lightgbm", "catboost"]
KM_COSTA = 10


def r(x, d=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def _leer(ruta):
    """CSV de un experimento, o None si todavía no se ha ejecutado."""
    return pd.read_csv(ruta, encoding="utf-8-sig") if os.path.exists(ruta) else None


def alternativas():
    """Alternativas evaluadas para mejorar el modelo (scripts experimento_*.py).

    Para que sean comparables, cada alternativa se mide por el cambio del MAE en
    validación cruzada frente a la referencia de su propio experimento (negativo =
    menos error); el R² en escala logarítmica se añade cuando el experimento lo guarda.
    Los experimentos que no se hayan ejecutado se omiten.
    """
    filas, notas = [], {}

    def fila(familia, nombre, mae, ref, r2=None, r2_ref=None):
        filas.append({"familia": familia, "nombre": nombre, "cambio": r((mae / ref - 1) * 100, 2),
                      "mae": r(mae, 0), "mae_ref": r(ref, 0),
                      "r2": None if r2 is None else r(r2, 4), "r2_ref": None if r2_ref is None else r(r2_ref, 4)})

    v = _leer(os.path.join(AMPLIADO, "experimento_vecinos.csv"))
    if v is not None:
        v = v[~v["hiperparametros_reajustados"].astype(bool)].set_index("variante")
        ref = v.loc["LightGBM ampliado (referencia)", "CV_MAE_eur"]
        fila("Precio de las vecinas", "Precio por m² de las 5, 10 y 25 más cercanas", v.loc["+ precio de las vecinas", "CV_MAE_eur"], ref)
        fila("Precio de las vecinas", "Solo vecinas del mismo tipo", v.loc["+ precio de las vecinas del mismo tipo", "CV_MAE_eur"], ref)

    t = _leer(os.path.join(AMPLIADO, "experimento_tramos.csv"))
    if t is not None:
        t = t.set_index("variante")
        ref, r2r = t.loc["referencia", "CV_MAE"], t.loc["referencia", "CV_R2_log"]
        for var, nombre in [("suave 10/90", "Ponderado por probabilidad (10/90)"),
                            ("suave 15/85", "Ponderado por probabilidad (15/85)"),
                            ("duro 15/85", "Tramo más probable (15/85)")]:
            fila("Modelos por tramo de precio", nombre, t.loc[var, "CV_MAE"], ref, t.loc[var, "CV_R2_log"], r2r)
        o = t.loc["oráculo 15/85"]
        notas["oraculo"] = {"r2": r(o["CV_R2_log"], 3), "r2_ref": r(r2r, 3),
                            "r2_real": r(t.loc["suave 15/85", "CV_R2_log"], 3),
                            "mae": r((o["CV_MAE"] / ref - 1) * 100)}

    c = _leer(os.path.join(AMPLIADO, "experimento_clusters.csv"))
    if c is not None:
        c = c.set_index("variante")
        ref, r2r = c.loc["referencia", "CV_MAE"], c.loc["referencia", "CV_R2_log"]
        sil = _leer(os.path.join(AMPLIADO, "silueta_clusters.csv"))
        k_sil = int(sil.loc[sil["silueta"].idxmax(), "k"]) if sil is not None else None
        opciones = [("clúster k silueta", f"Número de clúster (k = {k_sil}, por silueta)"),
                    ("distancias k silueta", f"Distancias a los centros (k = {k_sil}, por silueta)"),
                    ("clúster k=20", "Número de clúster (k = 20)")]
        for var, nombre in opciones:
            if var in c.index:
                fila("Clústeres de viviendas", nombre, c.loc[var, "CV_MAE"], ref, c.loc[var, "CV_R2_log"], r2r)

    x = _leer(os.path.join(AMPLIADO, "experimento_texto.csv"))
    if x is not None:
        x = x.set_index("variante")
        ref, r2r = x.loc["e5-small", "CV_MAE_eur"], x.loc["e5-small", "CV_R2_log"]
        for var, nombre in [("e5-base", "e5-base (768 dimensiones)"), ("e5-large", "e5-large (1024 dimensiones)")]:
            if var in x.index:
                fila("Modelo de texto más grande", nombre, x.loc[var, "CV_MAE_eur"], ref, x.loc[var, "CV_R2_log"], r2r)

    d = _leer(os.path.join(DIR_FINAL, "experimento_duan.csv"))
    duan = None
    if d is not None:
        d = d.set_index("variante")
        duan = [{"variante": k, "r2": r(d.loc[k, "prueba_R2_eur"], 3), "rmse": r(d.loc[k, "prueba_RMSE_eur"], 0),
                 "mae": r(d.loc[k, "prueba_MAE_eur"], 0), "mdape": r(d.loc[k, "prueba_MdAPE_pct"])}
                for k in ("sin corrección", "Duan global", "Duan por grupo")]
    return {"filas": filas, "duan": duan, **notas}


def validez():
    """Comprobaciones de validez del modelo final (src/auditoria.py y src/experimento_validez.py)."""
    dir_aud = os.path.join(RESULTADOS, "auditoria")
    salida = {}
    ref = _leer(os.path.join(dir_aud, "referencia_m2.csv"))
    if ref is not None:
        pr = ref[ref["evaluacion"] == "prueba"].set_index("modelo")
        b, m = pr.loc["superficie x €/m² de comparables"], pr.loc["modelo final"]
        salida["comparables"] = {"mae_ref": r(b["MAE_eur"], 0), "mdape_ref": r(b["MdAPE_pct"]),
                                 "mae": r(m["MAE_eur"], 0), "mdape": r(m["MdAPE_pct"]),
                                 "mejora": r((1 - m["MAE_eur"] / b["MAE_eur"]) * 100, 0)}
    esp = _leer(os.path.join(dir_aud, "validez_espacial.csv"))
    if esp is not None:
        e = esp[(esp["modelo"] == "final (con texto)")]
        nombres = {"aleatoria (KFold)": "Aleatoria", "por municipio (GroupKFold)": "Por municipio"}
        filas = []
        for v, g in e.groupby("validacion", sort=False):
            todas, cap = g[g["segmento"] == "todas"].iloc[0], g[g["segmento"] == "capitales"].iloc[0]
            filas.append({"validacion": nombres.get(v, "Por bloques de 20 km"), "mdape": r(todas["MdAPE_pct"]),
                          "r2": r(todas["R2_log"], 3), "r2_cap": r(cap["R2_log"], 3)})
        salida["espacial"] = filas
    tx = _leer(os.path.join(dir_aud, "validez_texto.csv"))
    if tx is not None:
        t = tx[tx["subconjunto"] == "todos"].set_index("variante")
        salida["texto"] = {"mae": r(t.loc["original", "MAE_eur"], 0), "mae_sin": r(t.loc["sin importes", "MAE_eur"], 0),
                           "r2": r(t.loc["original", "R2_log"], 3), "r2_sin": r(t.loc["sin importes", "R2_log"], 3)}
    dup = _leer(os.path.join(dir_aud, "casi_duplicados.csv"))
    if dup is not None:
        fila = dup[dup["conjunto de prueba"].str.contains("texto")].iloc[0]
        salida["duplicados"] = {"n": int(fila["excluidas"]), "mdape": r(fila["MdAPE_pct"])}
    return salida


def datos_panel():
    base = pd.read_csv(os.path.join(RESULTADOS, "resultados_modelos.csv")).set_index("modelo")
    ampl = pd.read_csv(os.path.join(AMPLIADO, "resultados_modelos.csv")).set_index("modelo")
    redes = pd.read_csv(os.path.join(AMPLIADO, "redes_neuronales.csv")).set_index("variante")
    abl = pd.read_csv(os.path.join(RESULTADOS, "ablacion_variables.csv")).set_index("variante")
    limpieza = pd.read_csv(os.path.join(PROCESADO, "informe_limpieza.csv"), encoding="utf-8-sig")
    prueba = pd.read_csv(os.path.join(DIR_FINAL, "predicciones_prueba.csv"))
    datos = pd.read_csv(DATOS, encoding="utf-8-sig", low_memory=False)

    y, p = np.log(prueba.precio_eur.values), np.log(prueba.pred_final.values)
    final = metricas(y, p)
    err = prueba.pred_final / prueba.precio_eur - 1
    dentro80 = prueba.precio_eur.between(prueba.inf_80, prueba.sup_80)
    dentro90 = prueba.precio_eur.between(prueba.inf_90, prueba.sup_90)

    # --- Indicadores principales ---
    kpis = {
        "viviendas": int(len(datos)), "municipios": int(datos.cod_ine.nunique()), "provincias": 8,
        "extraidos": int(limpieza.restantes.iloc[0]),
        "mae": r(final["MAE_eur"], 0), "mdape": r(final["MdAPE_pct"]), "r2": r(final["R2_eur"], 3),
        "rmse": r(final["RMSE_eur"], 0),
        "cobertura80": r(dentro80.mean() * 100), "cobertura90": r(dentro90.mean() * 100),
        "dentro20": r((err.abs() < 0.2).mean() * 100),
        "mejora_mae_base": r((1 - final["MAE_eur"] / base.loc["lightgbm", "test_MAE_eur"]) * 100),
        "mdape_lineal": r(base.loc["lineal", "test_MdAPE_pct"]),
        "precio_mediano": r(datos.precio_eur.median(), 0),
        "r2_log": r(r2_score(y, p), 3),
    }
    # Peso de las 10 viviendas con más error en el error cuadrático total (por qué el R² en euros es menor)
    e2 = np.sort((prueba.pred_final - prueba.precio_eur).values ** 2)[::-1]
    kpis["top10_sse"] = r(e2[:10].sum() / e2.sum() * 100, 0)
    kpis["top10_pct"] = r(10 / len(prueba) * 100)
    orden = np.argsort(-(prueba.pred_final - prueba.precio_eur).values ** 2)[:10]
    kpis["top10_precio_min"] = r(prueba.precio_eur.values[orden].min(), 0)

    # --- Embudo de datos ---
    embudo = [{"etapa": "Anuncios extraídos", "n": int(limpieza.restantes.iloc[0])},
              {"etapa": "Con ficha de detalle validada", "n": int(limpieza.restantes.iloc[1])},
              {"etapa": "Tras las 11 reglas de limpieza", "n": int(limpieza.restantes.iloc[-1])}]
    por_provincia = datos.provincia.value_counts().sort_index()
    provincias = [{"provincia": k, "n": int(v)} for k, v in por_provincia.items()]
    tipos = datos.tipo_vivienda.astype(str).str.lower().eq("casa").map({True: "Casas", False: "Pisos y otros"}).value_counts()

    # --- Comparación de modelos (variables iniciales) ---
    modelos = [{"modelo": NOMBRES_MODELO[m], "cv_mae": r(base.loc[m, "CV_MAE_eur"], 0),
                "cv_mae_desv": r(base.loc[m, "CV_MAE_eur_desv"], 0), "test_mdape": r(base.loc[m, "test_MdAPE_pct"]),
                "test_r2": r(base.loc[m, "test_R2_eur"], 3)} for m in ORDEN_MODELOS]

    # --- Evolución del modelo elegido ---
    corr = redes.loc["correccion_texto"]
    evolucion = [
        {"fase": "LightGBM inicial", "cv_mae": r(base.loc["lightgbm", "CV_MAE_eur"], 0),
         "test_mae": r(base.loc["lightgbm", "test_MAE_eur"], 0), "test_mdape": r(base.loc["lightgbm", "test_MdAPE_pct"]),
         "test_r2": r(base.loc["lightgbm", "test_R2_eur"], 3)},
        {"fase": "+ texto, geografía y renta", "cv_mae": r(ampl.loc["lightgbm", "CV_MAE_eur"], 0),
         "test_mae": r(ampl.loc["lightgbm", "test_MAE_eur"], 0), "test_mdape": r(ampl.loc["lightgbm", "test_MdAPE_pct"]),
         "test_r2": r(ampl.loc["lightgbm", "test_R2_eur"], 3)},
        {"fase": "+ corrección por texto (final)", "cv_mae": r(corr["CV_MAE_eur"], 0),
         "test_mae": r(final["MAE_eur"], 0), "test_mdape": r(final["MdAPE_pct"]), "test_r2": r(final["R2_eur"], 3)},
    ]

    # --- Ablación: cambio del MAE en CV respecto al modelo base (como en la memoria) ---
    ref = abl.loc["base", "CV_MAE_eur"]
    ablacion = [{"grupo": g, "cambio": r((abl.loc[f"base + {k}", "CV_MAE_eur"] / ref - 1) * 100)}
                for g, k in [("Geografía", "geo"), ("Texto del anuncio", "texto"), ("Renta municipal", "renta")]]
    ablacion.append({"grupo": "Los tres juntos", "cambio": r((abl.loc["todas", "CV_MAE_eur"] / ref - 1) * 100)})

    # --- Error por segmento y fiabilidad (conjunto de prueba, modelo final) ---
    prueba["ape"] = err.abs() * 100
    prueba["err"] = err * 100
    seg_prov = (prueba.groupby("provincia").ape.median().sort_values())
    segmentos_prov = [{"segmento": k, "mdape": r(v)} for k, v in seg_prov.items()]
    prueba["grupo"] = grupo_vivienda(prueba.tipo_vivienda)
    seg_tipo = prueba.groupby("grupo").ape.median()
    q = pd.qcut(prueba.precio_eur, 5, labels=[f"Q{i}" for i in range(1, 6)])
    quintiles = [{"q": str(k), "sesgo": r(prueba.err[q == k].median()), "mdape": r(prueba.ape[q == k].median()),
                  "cobertura": r(dentro80[q == k].mean() * 100),
                  "rango": f"{prueba.precio_eur[q == k].min() / 1000:,.0f}–{prueba.precio_eur[q == k].max() / 1000:,.0f} mil €".replace(",", ".")}
                 for k in q.cat.categories]
    with open(os.path.join(DIR_FINAL, "cuantiles_conformales.json"), encoding="utf-8") as f:
        cq = json.load(f)
    anchura = {g: [r((np.exp(cq[g]["80"][0]) - 1) * 100), r((np.exp(cq[g]["80"][1]) - 1) * 100)]
               for g in ("piso_otros", "casa")}

    # --- Importancia de las variables (SHAP del modelo final) y territorio ---
    guardado = joblib.load(os.path.join(MODELOS_DIR, "modelo_final.joblib"))
    X_train, X_test = cargar_conjuntos()[:2]
    X = pd.concat([X_train, X_test], ignore_index=True)[guardado["columnas"]]
    contrib = guardado["modelo"].base_.predict(X, pred_contrib=True)[:, :-1]
    shap = pd.DataFrame(contrib, columns=guardado["columnas"]).T.groupby(_nombre).sum().T
    imp = shap.abs().mean().sort_values(ascending=False)
    importancia = [{"variable": k, "valor": r(v / imp.sum() * 100)} for k, v in imp.head(10).items()]
    costa = (X["dist_costa_km"] < KM_COSTA).values
    pesos = {}
    for zona, m in (("Costa", costa), ("Interior", ~costa)):
        z = shap[m].abs().mean()
        pesos[zona] = (z / z.sum() * 100)
    # 12 variables más importantes, ordenadas de más peso relativo en el interior a más en la costa
    principales = list(imp.head(12).index)
    territorio = sorted([{"variable": v, "costa": r(pesos["Costa"][v]), "interior": r(pesos["Interior"][v])}
                         for v in principales], key=lambda f: f["costa"] - f["interior"])
    equip = []
    for col, nombre in [("piscina", "Piscina"), ("parking", "Garaje"), ("jardin", "Jardín"),
                        ("aire_acondicionado", "Aire acondicionado"), ("terraza", "Terraza"), ("ascensor", "Ascensor")]:
        tiene = X[col].values == 1
        fila = {"equipamiento": nombre}
        for zona, m in (("costa", costa), ("interior", ~costa)):
            fila[zona] = r(np.expm1(np.median(shap.loc[tiene & m, _nombre(col)])) * 100)
        equip.append(fila)

    return {"kpis": kpis, "embudo": embudo, "provincias": provincias,
            "tipos": {k: int(v) for k, v in tipos.items()}, "modelos": modelos, "evolucion": evolucion,
            "ablacion": ablacion, "segmentos_prov": segmentos_prov,
            "segmentos_tipo": {"Pisos y otros": r(seg_tipo["piso_otros"]), "Casas": r(seg_tipo["casa"])},
            "quintiles": quintiles, "anchura": anchura, "importancia": importancia,
            "territorio": territorio, "equipamiento": equip, "n_prueba": int(len(prueba)),
            "n_costa": int(costa.sum()), "n_interior": int((~costa).sum()), "alternativas": alternativas(), "validez": validez()}


PLANTILLA = r'''<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Panel de resultados · Precio de la vivienda en Andalucía</title>
<meta name="description" content="Resultados clave del TFM: predicción del precio de oferta de la vivienda en Andalucía con aprendizaje automático.">
<meta name="theme-color" content="#73EDFF">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' fill='%2373EDFF'/><path d='M7 17l9-8 9 8v8H7z' fill='%23000078'/></svg>">
<style>
@font-face{font-family:"Barlow";font-weight:400;font-display:swap;src:url(fuentes/barlow-latin-400-normal.woff2) format("woff2")}
@font-face{font-family:"Barlow";font-weight:600;font-display:swap;src:url(fuentes/barlow-latin-600-normal.woff2) format("woff2")}
@font-face{font-family:"Barlow";font-weight:700;font-display:swap;src:url(fuentes/barlow-latin-700-normal.woff2) format("woff2")}
:root{
  /* Azules corporativos de la UOC: azul oscuro (tipografía) y azul claro (marca) */
  --uoc:#000078; --cian:#73EDFF; --cian-suave:#DDFAFF;
  /* Colores de datos derivados (validados para daltonismo y contraste sobre blanco) */
  --azul:#3D3DC2; --azul-claro:#A3A3E3; --naranja:#E0662A; --gris:#BDBFCC;
  --fondo:#F6F5F2; --tarjeta:#FFFFFF; --borde:#E4E1DA; --linea:#EEECE7;
  --texto:#000078; --cuerpo:#2B2B5E; --suave:#5C5C85; --tenue:#8A8AA6;
  --radio:4px;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:60px;-webkit-text-size-adjust:100%}
body{margin:0;background:var(--fondo);color:var(--cuerpo);
  font:16px/1.5 "Barlow",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;font-variant-numeric:tabular-nums}
a{color:var(--uoc)}
h1,h2,h3{color:var(--texto)}
.envoltura{max-width:1240px;margin:0 auto;padding:0 32px}

/* Navegación */
nav.secciones{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--borde)}
nav.secciones .envoltura{display:flex;align-items:center;gap:2px;overflow-x:auto;scrollbar-width:none;height:56px}
nav.secciones .envoltura::-webkit-scrollbar{display:none}
nav.secciones .marca{flex:none;font-weight:700;color:var(--uoc);text-decoration:none;margin-right:18px;display:flex;align-items:center;gap:8px;font-size:15px}
nav.secciones .marca i{width:22px;height:22px;background:var(--cian);clip-path:polygon(0 0,100% 0,100% 100%,35% 100%);display:inline-block}
nav.secciones a.sec{flex:none;text-decoration:none;color:var(--suave);font-size:15px;font-weight:600;padding:16px 12px;white-space:nowrap;border-bottom:3px solid transparent;margin-bottom:-1px}
nav.secciones a.sec:hover{color:var(--uoc)}
nav.secciones a.sec.activo{color:var(--uoc);border-bottom-color:var(--cian)}
nav.secciones a.mapa{margin-left:auto;flex:none;background:var(--uoc);color:#fff;text-decoration:none;font-weight:600;font-size:14px;padding:8px 14px;border-radius:2px;white-space:nowrap}

/* Portada */
header.portada{background:var(--cian);color:var(--uoc);position:relative;overflow:hidden}
.portada-rejilla{display:grid;grid-template-columns:1fr 360px;min-height:440px}
.portada-texto{padding:56px 48px 56px 0;position:relative;z-index:1}
.etiqueta{display:inline-block;font-size:13px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;background:var(--uoc);color:var(--cian);padding:5px 10px;margin-bottom:22px}
h1{font-size:clamp(32px,4.6vw,56px);line-height:1.02;margin:0 0 20px;font-weight:700;letter-spacing:-.015em;max-width:780px}
.lema{font-size:clamp(17px,1.7vw,20px);line-height:1.4;max-width:680px;margin:0 0 18px;color:var(--uoc)}
.autor{font-size:15px;font-weight:600;margin-bottom:28px}
.acciones{display:flex;gap:10px;flex-wrap:wrap}
.boton{display:inline-flex;align-items:center;gap:8px;padding:12px 20px;border-radius:2px;font-weight:700;font-size:15px;text-decoration:none;transition:background .15s,color .15s}
.boton.primario{background:var(--uoc);color:#fff}
.boton.primario:hover{background:#1A1A99}
.boton.secundario{border:2px solid var(--uoc);color:var(--uoc);padding:10px 18px}
.boton.secundario:hover{background:var(--uoc);color:var(--cian)}
.boton svg{width:18px;height:18px}
.portada-cifra{background:var(--uoc);color:#fff;position:relative;display:flex;flex-direction:column;justify-content:flex-end;padding:40px 0 48px 64px;margin-right:-100vw;padding-right:100vw;
  clip-path:polygon(120px 0,100% 0,100% 100%,0 100%)}
.portada-cifra .grande{font-size:clamp(56px,6vw,84px);font-weight:700;line-height:.95;color:var(--cian);letter-spacing:-.02em}
.portada-cifra .que{font-size:18px;font-weight:600;margin:6px 0 18px}
.portada-cifra .det{display:flex;gap:22px;font-size:14px;color:#C9C9F0}
.portada-cifra .det b{display:block;font-size:26px;color:#fff;line-height:1.1}

/* KPI */
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:0;margin-top:32px;background:var(--tarjeta);border:1px solid var(--borde)}
.kpi{padding:20px 20px 18px;display:flex;flex-direction:column;min-width:0;border-right:1px solid var(--linea);position:relative}
.kpi:last-child{border-right:0}
.kpi .nombre{font-size:13px;font-weight:700;color:var(--suave);text-transform:uppercase;letter-spacing:.06em}
.kpi .cifra{font-size:clamp(30px,2.8vw,40px);font-weight:700;letter-spacing:-.02em;margin:4px 0 4px;color:var(--uoc);white-space:nowrap;line-height:1.1}
.kpi .cifra small{font-size:.5em;font-weight:600;margin-left:3px}
.kpi .contexto{font-size:14px;color:var(--suave);line-height:1.35}
.kpi .contexto b{color:var(--uoc)}
.kpi.destacado::before{content:"";position:absolute;left:0;right:0;top:-1px;height:4px;background:var(--cian)}

/* Secciones */
section{padding:56px 0 4px}
.cabecera-seccion{display:flex;align-items:center;gap:14px;margin-bottom:10px}
.cabecera-seccion .num{flex:none;width:40px;height:40px;display:grid;place-items:center;background:var(--cian);color:var(--uoc);font-weight:700;font-size:16px;
  clip-path:polygon(0 0,100% 0,100% 100%,28% 100%)}
h2{font-size:clamp(24px,2.6vw,32px);margin:0;letter-spacing:-.01em;line-height:1.1}
.intro{color:var(--cuerpo);margin:0 0 22px;max-width:860px;font-size:17px}
.rejilla{display:grid;grid-template-columns:repeat(12,1fr);gap:16px}
.c3{grid-column:span 3}.c4{grid-column:span 4}.c5{grid-column:span 5}.c6{grid-column:span 6}.c7{grid-column:span 7}.c8{grid-column:span 8}.c12{grid-column:span 12}
.tarjeta{background:var(--tarjeta);border:1px solid var(--borde);border-radius:var(--radio);padding:22px 22px 16px;min-width:0;display:flex;flex-direction:column}
.tarjeta h3{font-size:18px;margin:0 0 4px;line-height:1.25}
.tarjeta .clave{font-size:15px;color:var(--suave);margin:0 0 18px;line-height:1.4}
.tarjeta .pie{font-size:13px;color:var(--tenue);margin-top:auto;padding-top:14px;line-height:1.4}
.leyenda{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;color:var(--suave);margin:-6px 0 14px}
.leyenda span{display:inline-flex;align-items:center;gap:6px}
.leyenda i{width:11px;height:11px;border-radius:2px;display:inline-block}
.leyenda i.punto{border-radius:50%}
.leyenda i.linea{width:14px;height:0;border-top:2px dashed var(--uoc);border-radius:0}

/* Gráficos de barras (HTML) */
.barras{display:grid;grid-template-columns:minmax(90px,max-content) 1fr auto;column-gap:12px;row-gap:10px;align-items:center}
.barras .fila{display:contents}
.barras .et{font-size:14.5px;color:var(--cuerpo);line-height:1.25;max-width:220px}
.barras .et small{display:block;color:var(--tenue);font-size:12.5px}
.pista{position:relative;height:20px}
.pista.doble{height:28px}
.barra{position:absolute;top:3px;bottom:3px;border-radius:0 3px 3px 0;background:var(--azul);transition:opacity .15s}
.barra.neg{border-radius:3px 0 0 3px}
.pista.doble .barra{bottom:auto;height:11px}
.pista.doble .barra.b2{top:15px}
.barras .val{font-size:14.5px;font-weight:700;text-align:right;white-space:nowrap;color:var(--uoc)}
.barras .val small{display:block;font-weight:600;color:var(--tenue);font-size:12.5px}
.cero{position:absolute;top:-4px;bottom:-4px;width:1px;background:#8A8AA6}
.ref{position:absolute;top:-6px;bottom:-6px;border-left:2px dashed var(--uoc);opacity:.6}
.bigote{position:absolute;top:50%;height:2px;background:var(--uoc);opacity:.7;transform:translateY(-50%)}
.bigote::before,.bigote::after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:inherit}
.bigote::before{left:0}.bigote::after{right:0}
.fila:hover .barra,.fila.foco .barra{opacity:.8}
.barras .eje{grid-column:2;position:relative;height:16px;font-size:12px;color:var(--tenue);margin-top:2px}
.eje span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.pt{position:absolute;top:50%;width:12px;height:12px;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 2px #fff}
.union{position:absolute;top:50%;height:2px;background:#C9C9DB;transform:translateY(-50%)}
.rango{position:absolute;top:4px;bottom:4px;border-radius:3px}

/* Embudo */
.embudo{display:flex;flex-direction:column;gap:6px}
.etapa{position:relative;padding:12px 16px;background:var(--azul);color:#fff;display:flex;justify-content:space-between;align-items:center;gap:12px;margin:0 auto}
.etapa .n{font-size:24px;font-weight:700}
.etapa .t{font-size:14.5px;font-weight:600}
.etapa .p{font-size:13px;opacity:.9}

/* Mini indicadores */
.minis{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.mini{background:var(--fondo);padding:12px 14px;border-left:3px solid var(--cian)}
.mini .cifra{font-size:clamp(20px,1.8vw,24px);font-weight:700;color:var(--uoc);white-space:nowrap}
.minis-col{grid-template-columns:1fr}
.mini.tenue{border-left-color:var(--gris)}
.mini.hueco{background:#fff;border:1px dashed var(--gris);border-left:3px dashed var(--gris)}
.mini .nombre{font-size:14px;color:var(--suave)}
.reparto{display:flex;height:32px;overflow:hidden;gap:2px;margin:6px 0 8px}
.reparto div{display:flex;align-items:center;justify-content:center;color:#fff;font-size:14px;font-weight:700}

/* Tabla */
table{width:100%;border-collapse:collapse;font-size:15px}
th,td{padding:9px 6px;text-align:right;border-bottom:1px solid var(--linea);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{font-size:12.5px;color:var(--suave);font-weight:700;text-transform:uppercase;letter-spacing:.05em;border-bottom:2px solid var(--uoc)}
td{color:var(--cuerpo)}
tr.elegido td{background:var(--cian-suave);font-weight:700;color:var(--uoc)}
td .chip{display:inline-block;font-size:11px;font-weight:700;color:var(--cian);background:var(--uoc);padding:1px 7px;margin-left:6px;vertical-align:2px;text-transform:uppercase;letter-spacing:.04em}
details.datos{margin-top:12px;font-size:14px}
details.datos summary{cursor:pointer;color:var(--uoc);font-weight:600;list-style:none;display:inline-flex;align-items:center;gap:6px}
details.datos summary::-webkit-details-marker{display:none}
details.datos summary::before{content:"▸";font-size:11px;transition:transform .15s}
details.datos[open] summary::before{transform:rotate(90deg)}
details.datos .tabla{overflow-x:auto;margin-top:8px}

/* Pasos de mejora */
.pasos{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:18px}
.paso{border:1px solid var(--borde);padding:10px 12px;position:relative;background:var(--fondo)}
.paso.final{border-color:var(--uoc);background:var(--cian-suave)}
.paso .f{font-size:14px;color:var(--uoc);font-weight:700;line-height:1.25;min-height:36px}
.paso .m{display:flex;justify-content:space-between;font-size:14px;margin-top:6px;color:var(--suave)}
.paso .m b{color:var(--uoc)}

/* Tooltip */
#tip{position:fixed;z-index:50;pointer-events:none;background:var(--uoc);color:#fff;font-size:14px;line-height:1.4;
  padding:9px 12px;max-width:270px;box-shadow:0 6px 20px rgba(0,0,60,.25);opacity:0;transition:opacity .1s;border-left:4px solid var(--cian)}
#tip.ver{opacity:1}

/* Llamada al mapa y pie */
.cta-mapa{display:grid;grid-template-columns:1fr auto;align-items:center;gap:20px;background:var(--uoc);color:#fff;padding:32px 36px;margin-top:48px;position:relative;overflow:hidden}
.cta-mapa::after{content:"";position:absolute;right:0;top:0;bottom:0;width:180px;background:var(--cian);clip-path:polygon(60% 0,100% 0,100% 100%,0 100%);opacity:.95}
.cta-mapa h3{margin:0 0 6px;font-size:24px;color:#fff}
.cta-mapa p{margin:0;color:#C9C9F0;font-size:16px}
.cta-mapa .boton{position:relative;z-index:1;background:#fff;color:var(--uoc);margin-right:120px}
.cta-mapa .boton:hover{background:var(--cian)}
footer{margin-top:56px;background:var(--uoc);color:#C9C9F0;padding:36px 0 44px;font-size:15px}
footer .columnas{display:grid;grid-template-columns:2fr 1fr;gap:32px}
footer h4{margin:0 0 8px;color:var(--cian);font-size:14px;text-transform:uppercase;letter-spacing:.06em}
footer p{margin:0 0 10px}
footer b{color:#fff}
footer a{color:#fff}

/* Responsive */
@media (max-width:1080px){
  .kpis{grid-template-columns:repeat(3,1fr)}
  .kpi:nth-child(3){border-right:0}
  .kpi:nth-child(-n+3){border-bottom:1px solid var(--linea)}
  .c4,.c5,.c7{grid-column:span 6}.c3,.c8{grid-column:span 12}
  #t-muestra .minis{grid-template-columns:repeat(4,1fr)}
  .portada-rejilla{grid-template-columns:1fr 300px}
  .portada-cifra{padding-left:56px}
}
@media (max-width:760px){
  body{font-size:15.5px}
  .envoltura{padding:0 18px}
  nav.secciones .envoltura{height:50px}
  nav.secciones .marca span{display:none}
  nav.secciones a.sec{font-size:14.5px;padding:14px 9px}
  nav.secciones a.mapa{margin-left:8px}
  .portada-rejilla{grid-template-columns:1fr;min-height:0}
  .portada-texto{padding:32px 0 28px}
  .portada-cifra{margin:0 -18px;padding:28px 18px 30px 64px;clip-path:polygon(56px 0,100% 0,100% 100%,0 100%)}
  .portada-cifra .det{gap:18px}
  .acciones{flex-direction:column}
  .boton{justify-content:center}
  .kpis{grid-template-columns:repeat(2,1fr);margin-top:20px}
  .kpi{padding:14px;border-bottom:1px solid var(--linea)}
  .kpi:nth-child(odd){border-right:1px solid var(--linea)}
  .kpi:nth-child(even){border-right:0}
  .kpi:nth-last-child(-n+2){border-bottom:0}
  .kpi .contexto{font-size:13.5px}
  .c3,.c4,.c5,.c6,.c7,.c8,.c12{grid-column:span 12}
  #t-muestra .minis{grid-template-columns:repeat(2,1fr)}
  section{padding-top:40px}
  .tarjeta{padding:18px 16px 14px}
  .barras{grid-template-columns:minmax(72px,38%) 1fr auto;column-gap:8px}
  .barras .et{font-size:14px}
  .pasos{gap:6px}
  .paso{padding:8px}
  .paso .f{font-size:12.5px;min-height:46px}
  .paso .m{font-size:12.5px}
  .barras.apilar{display:block}
  .barras.apilar .fila{display:grid;grid-template-columns:1fr auto;grid-template-areas:"et val" "pista pista";column-gap:8px;row-gap:6px;margin-bottom:12px}
  .barras.apilar .et{grid-area:et;max-width:none}
  .barras.apilar .val{grid-area:val}
  .barras.apilar .val small{display:inline;margin-left:4px}
  .barras.apilar .pista{grid-area:pista;margin:0 8px}
  .barras.apilar .eje{margin:0 8px}
  .cta-mapa{grid-template-columns:1fr;padding:26px 20px 24px}
  .cta-mapa::after{width:70px}
  .cta-mapa .boton{margin-right:0}
  .cta-mapa div{padding-right:40px}
  footer .columnas{grid-template-columns:1fr}
  #tabla-duan{font-size:13px}
  #tabla-duan th,#tabla-duan td{padding:8px 4px}
  #tabla-duan .chip{display:none}
  #tabla-duan td:first-child{white-space:normal}
}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}*{transition:none!important}}
</style>
</head>
<body>

<nav class="secciones" aria-label="Secciones">
  <div class="envoltura">
    <a class="marca" href="#"><i></i><span>TFM · UOC</span></a>
    <a class="sec" href="#resumen">Resumen</a>
    <a class="sec" href="#datos">Datos</a>
    <a class="sec" href="#modelos">Modelos</a>
    <a class="sec" href="#mejora">Mejora</a>
    <a class="sec" href="#alternativas">Alternativas</a>
    <a class="sec" href="#validez">Validez</a>
    <a class="sec" href="#variables">Variables</a>
    <a class="sec" href="#fiabilidad">Fiabilidad</a>
    <a class="sec" href="#territorio">Territorio</a>
    <a class="mapa" href="mapa.html">Mapa ↗</a>
  </div>
</nav>

<header class="portada">
  <div class="envoltura portada-rejilla">
    <div class="portada-texto">
      <span class="etiqueta">Trabajo Final de Máster</span>
      <h1>Predicción del precio de la vivienda en Andalucía con aprendizaje automático</h1>
      <p class="lema">Un modelo que estima cuánto se pide por una vivienda a partir de sus características, su ubicación y el texto del anuncio, y que acompaña cada estimación de un intervalo calibrado.</p>
      <div class="autor">Mario Aroca Páez · Universitat Oberta de Catalunya · Diciembre de 2026</div>
      <div class="acciones">
        <a class="boton primario" href="mapa.html">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 4 3 6v14l6-2 6 2 6-2V4l-6 2-6-2z"/><path d="M9 4v14M15 6v14"/></svg>
          Mapa de predicciones</a>
        <a class="boton secundario" href="https://github.com/MarioArocaPaez/tfm-vivienda-andalucia" target="_blank" rel="noopener">
          <svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.53-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.73-1.55-2.56-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.42-2.69 5.4-5.25 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5z"/></svg>
          Código en GitHub</a>
      </div>
    </div>
    <div class="portada-cifra" id="portada-cifra"></div>
  </div>
</header>

<main class="envoltura">
  <div class="kpis" id="resumen"></div>

  <section id="datos">
    <div class="cabecera-seccion"><span class="num">01</span><h2>Los datos</h2></div>
    <p class="intro" id="intro-datos"></p>
    <div class="rejilla">
      <div class="tarjeta c4">
        <h3>Del anuncio extraído a la muestra final</h3>
        <p class="clave" id="clave-embudo"></p>
        <div class="embudo" id="g-embudo"></div>
        <div class="pie">Fuente: anuncios de venta de Fotocasa. Los datos individuales no se publican.</div>
      </div>
      <div class="tarjeta c5">
        <h3>Viviendas por provincia</h3>
        <p class="clave" id="clave-prov"></p>
        <div id="g-provincias"></div>
      </div>
      <div class="tarjeta c3" id="t-muestra">
        <h3>Composición de la muestra</h3>
        <p class="clave">Tipo de vivienda y tamaño de la muestra.</p>
        <div id="g-tipos"></div>
        <div class="minis" id="g-minis"></div>
      </div>
    </div>
  </section>

  <section id="modelos">
    <div class="cabecera-seccion"><span class="num">02</span><h2>Comparación de algoritmos</h2></div>
    <p class="intro">Cinco algoritmos entrenados con las mismas variables iniciales y evaluados con validación cruzada de 5 particiones; el elegido se confirma después en el conjunto de prueba.</p>
    <div class="rejilla">
      <div class="tarjeta c7">
        <h3>Error absoluto medio en validación cruzada</h3>
        <p class="clave" id="clave-modelos"></p>
        <div class="leyenda"><span><i style="background:var(--uoc)"></i>Modelo elegido</span><span><i style="background:var(--gris)"></i>Resto</span><span><i class="linea" style="border-top-style:solid;opacity:.6"></i>± 1 desviación entre particiones</span></div>
        <div id="g-modelos"></div>
      </div>
      <div class="tarjeta c5">
        <h3>Resultado en el conjunto de prueba</h3>
        <p class="clave">Los métodos de árboles con <i>boosting</i> quedan muy cerca entre sí y muy por delante de la regresión lineal.</p>
        <div style="overflow-x:auto"><table id="tabla-modelos"></table></div>
        <div class="pie">MdAPE: error porcentual absoluto mediano. R² calculado sobre el precio en euros.</div>
      </div>
    </div>
  </section>

  <section id="mejora">
    <div class="cabecera-seccion"><span class="num">03</span><h2>Cómo se mejoró el modelo</h2></div>
    <p class="intro">Sobre el LightGBM inicial se añadieron variables de geografía, de texto del anuncio y de renta municipal, y por último una corrección basada en una representación semántica del texto (<i>embeddings</i>).</p>
    <div class="rejilla">
      <div class="tarjeta c7">
        <h3>Evolución del error del modelo elegido</h3>
        <p class="clave" id="clave-evolucion"></p>
        <div class="pasos" id="g-pasos"></div>
        <div class="leyenda"><span><i style="background:var(--gris)"></i>Validación cruzada</span><span><i style="background:var(--azul)"></i>Conjunto de prueba</span></div>
        <div id="g-evolucion"></div>
      </div>
      <div class="tarjeta c5">
        <h3>Aportación de cada grupo de variables</h3>
        <p class="clave" id="clave-ablacion"></p>
        <div id="g-ablacion"></div>
        <div class="minis" id="g-ablacion-minis" style="margin-top:22px"></div>
        <div class="pie">Cambio del MAE en validación cruzada al añadir cada grupo al modelo inicial (estudio de ablación). Negativo = menos error.</div>
      </div>
    </div>
  </section>

  <section id="alternativas">
    <div class="cabecera-seccion"><span class="num">04</span><h2>Alternativas evaluadas</h2></div>
    <p class="intro" id="intro-alt"></p>
    <div class="rejilla">
      <div class="tarjeta c7">
        <h3>Cambio del error con cada alternativa</h3>
        <p class="clave" id="clave-alt"></p>
        <div class="leyenda"><span><i style="background:var(--azul)"></i>Menos error</span><span><i style="background:var(--naranja)"></i>Más error</span></div>
        <div id="g-alt"></div>
        <div class="pie">Cambio del MAE en validación cruzada frente a la referencia de cada experimento: el LightGBM ampliado o, para el modelo de texto, el modelo final con e5-small. Negativo = menos error.</div>
      </div>
      <div class="tarjeta c5">
        <h3>¿Y si se conociera el tramo de precio?</h3>
        <p class="clave" id="clave-oraculo"></p>
        <div class="minis minis-col" id="g-oraculo"></div>
        <div class="pie">R² en escala logarítmica, validación cruzada. El tramo real no se puede conocer al predecir: es una cota teórica, no un modelo utilizable.</div>
      </div>
      <div class="tarjeta c6">
        <h3>Dos formas de medir el R²</h3>
        <p class="clave" id="clave-r2"></p>
        <div class="minis" id="g-r2"></div>
        <div class="pie">Conjunto de prueba. El R² en euros se basa en el error al cuadrado, por lo que lo dominan las viviendas más caras.</div>
      </div>
      <div class="tarjeta c6">
        <h3>Corrección de Duan al volver a euros</h3>
        <p class="clave">El modelo predice el logaritmo del precio y, al deshacerlo sin corrección, su estimación queda por debajo de la media. La corrección de Duan estima la media: mejora el R² y el RMSE a costa de algo de MAE y MdAPE.</p>
        <div style="overflow-x:auto"><table id="tabla-duan"></table></div>
        <div class="pie">Conjunto de prueba. Factores estimados con los residuos fuera de muestra del entrenamiento. La predicción sin corrección se mantiene como principal y la de Duan, como estimación alternativa del precio medio.</div>
      </div>
    </div>
  </section>

  <section id="validez">
    <div class="cabecera-seccion"><span class="num">05</span><h2>¿Son fiables estos resultados?</h2></div>
    <p class="intro" id="intro-validez"></p>
    <div class="rejilla">
      <div class="tarjeta c4">
        <h3>Frente a una valoración por comparables</h3>
        <p class="clave" id="clave-comparables"></p>
        <div class="minis minis-col" id="g-comparables"></div>
        <div class="pie">Conjunto de prueba. Referencia: superficie × mediana del €/m² de las viviendas de entrenamiento del mismo municipio y tipo.</div>
      </div>
      <div class="tarjeta c4">
        <h3>En zonas que no ha visto</h3>
        <p class="clave" id="clave-espacial"></p>
        <div style="overflow-x:auto"><table id="tabla-espacial"></table></div>
        <div class="pie">Validación cruzada sobre entrenamiento, dejando fuera municipios enteros o bloques de 20 × 20 km en cada pliegue. R² cap.: R² logarítmico en las capitales.</div>
      </div>
      <div class="tarjeta c4">
        <h3>¿Lee el precio escrito en el anuncio?</h3>
        <p class="clave" id="clave-fuga"></p>
        <div class="minis minis-col" id="g-fuga"></div>
        <div class="pie">Validación cruzada. Corrección por texto con los embeddings calculados tras tapar los importes en euros.</div>
      </div>
    </div>
  </section>

  <section id="variables">
    <div class="cabecera-seccion"><span class="num">06</span><h2>Qué mira el modelo</h2></div>
    <p class="intro">Importancia de las variables según los valores SHAP del modelo final: cuánto mueve, en promedio, cada variable la predicción de una vivienda.</p>
    <div class="rejilla">
      <div class="tarjeta c7">
        <h3>Las 10 variables más influyentes</h3>
        <p class="clave" id="clave-importancia"></p>
        <div id="g-importancia"></div>
        <div class="pie">Porcentaje del valor SHAP absoluto medio sobre el total; las variables codificadas en varias columnas se suman.</div>
      </div>
      <div class="tarjeta c5">
        <h3>Cuánto suma cada equipamiento</h3>
        <p class="clave" id="clave-equip"></p>
        <div class="leyenda"><span><i style="background:var(--azul)"></i>Costa (&lt; 10 km del mar)</span><span><i style="background:var(--naranja)"></i>Interior</span></div>
        <div id="g-equip"></div>
        <div class="pie">Efecto mediano sobre el precio predicho en las viviendas que lo tienen, según SHAP.</div>
      </div>
    </div>
  </section>

  <section id="fiabilidad">
    <div class="cabecera-seccion"><span class="num">07</span><h2>¿Cuánto fiarse de una predicción?</h2></div>
    <p class="intro" id="intro-fiabilidad"></p>
    <div class="rejilla">
      <div class="tarjeta c6">
        <h3>Sesgo según el precio de la vivienda</h3>
        <p class="clave" id="clave-sesgo"></p>
        <div class="leyenda"><span><i style="background:var(--naranja)"></i>Sobreestima</span><span><i style="background:var(--azul)"></i>Subestima</span></div>
        <div id="g-sesgo"></div>
        <div class="pie">Error mediano con signo, (predicción − precio) / precio, por quintil de precio real.</div>
      </div>
      <div class="tarjeta c6">
        <h3>Cobertura del intervalo del 80 %</h3>
        <p class="clave" id="clave-cobertura"></p>
        <div class="leyenda"><span><i class="linea"></i>Objetivo: 80 %</span></div>
        <div id="g-cobertura"></div>
        <div class="pie">Porcentaje de viviendas de prueba cuyo precio real cae dentro del intervalo de predicción.</div>
      </div>
      <div class="tarjeta c6">
        <h3>Error típico por provincia</h3>
        <p class="clave" id="clave-provincias-err"></p>
        <div id="g-err-prov"></div>
      </div>
      <div class="tarjeta c6">
        <h3>Anchura del intervalo del 80 %</h3>
        <p class="clave" id="clave-anchura"></p>
        <div id="g-anchura"></div>
        <div class="minis" id="g-err-tipo" style="margin-top:18px"></div>
        <div class="pie">Intervalos empíricos, calibrados con los residuos fuera de muestra por separado para casas y para pisos y otros.</div>
      </div>
    </div>
  </section>

  <section id="territorio">
    <div class="cabecera-seccion"><span class="num">08</span><h2>Costa e interior</h2></div>
    <p class="intro" id="intro-territorio"></p>
    <div class="rejilla">
      <div class="tarjeta c12">
        <h3>Peso de cada variable en la costa y en el interior</h3>
        <p class="clave">En el interior pesa más el mercado del municipio (compraventas, población, renta, distancia a la capital); en la costa, la ubicación y la piscina.</p>
        <div class="leyenda"><span><i class="punto" style="background:var(--azul)"></i>Costa</span><span><i class="punto" style="background:var(--naranja)"></i>Interior</span></div>
        <div id="g-territorio"></div>
        <div class="pie">Porcentaje del valor SHAP absoluto medio dentro de cada zona, para las 12 variables más influyentes.</div>
      </div>
    </div>

    <div class="cta-mapa">
      <div><h3>Explora las predicciones vivienda a vivienda</h3>
        <p>Mapa con el precio real, el precio predicho y el intervalo de cada vivienda, con ubicaciones aproximadas.</p></div>
      <a class="boton" href="mapa.html">Abrir el mapa →</a>
    </div>
  </section>
</main>

<footer>
  <div class="envoltura columnas">
    <div>
      <h4>Notas de método</h4>
      <p id="nota-metodo"></p>
      <p>El modelo predice precios de <b>oferta</b> (lo que se pide en el anuncio), no precios de cierre. Solo se publican resultados agregados; los anuncios individuales no se redistribuyen.</p>
    </div>
    <div>
      <h4>Trabajo Final de Máster</h4>
      <p><b>Mario Aroca Páez</b><br>Universitat Oberta de Catalunya</p>
      <p><a href="mapa.html">Mapa interactivo</a> · <a href="https://github.com/MarioArocaPaez/tfm-vivienda-andalucia" target="_blank" rel="noopener">Repositorio</a></p>
    </div>
  </div>
</footer>

<div id="tip" role="tooltip"></div>

<script>
const D = __DATOS__;
const C = {uoc: "#000078", azul: "#3D3DC2", claro: "#A3A3E3", naranja: "#E0662A", gris: "#BDBFCC"};

/* ---------- Formato español ---------- */
function num(v, d = 0) {
  const p = Math.abs(v).toFixed(d).split(".");
  p[0] = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  return (v < 0 ? "−" : "") + p.join(",");
}
const eur = v => num(v) + "\u00a0€";
const pct = (v, d = 1) => num(v, d) + "\u00a0%";
const signo = (v, d = 1) => (v > 0 ? "+" : "") + num(v, d) + "\u00a0%";
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");

/* ---------- Tabla de datos plegable bajo cada gráfico ---------- */
function tablaDatos(cols, filas) {
  return `<details class="datos"><summary>Ver datos</summary><div class="tabla"><table><thead><tr>${
    cols.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>${
    filas.map(f => `<tr>${f.map(v => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>`;
}

/* ---------- Barras horizontales (con cero opcional en medio) ---------- */
// filas: {et, sub, v, color, tip, val, err}; op: {min, max, ref, refTxt}
function barras(el, filas, op = {}) {
  const min = op.min ?? 0, max = op.max ?? Math.max(...filas.map(f => f.v + (f.err || 0))) * 1.02;
  const x = v => (v - min) / (max - min) * 100;
  const z = x(0);
  let h = `<div class="barras ${op.apilar ? "apilar" : ""}">`;
  for (const f of filas) {
    const a = Math.min(x(f.v), z), b = Math.max(x(f.v), z);
    h += `<div class="fila" data-tip="${esc(f.tip || "")}">
      <div class="et">${f.et}${f.sub ? `<small>${f.sub}</small>` : ""}</div>
      <div class="pista">
        ${min < 0 ? `<div class="cero" style="left:${z}%"></div>` : ""}
        <div class="barra ${f.v < 0 ? "neg" : ""}" style="left:${a}%;width:${Math.max(b - a, .4)}%;background:${f.color || C.azul}"></div>
        ${f.err ? `<div class="bigote" style="left:${x(f.v - f.err)}%;width:${x(f.v + f.err) - x(f.v - f.err)}%"></div>` : ""}
        ${op.ref != null ? `<div class="ref" style="left:${x(op.ref)}%"></div>` : ""}
      </div>
      <div class="val">${f.val}</div></div>`;
  }
  el.innerHTML = h + `</div>` + (op.tabla || "");
}

/* ---------- Dos barras por fila (series comparadas) ---------- */
function barrasDobles(el, filas, series, op = {}) {
  const vals = filas.flatMap(f => [f.a, f.b]);
  const min = op.min ?? Math.min(0, ...vals), max = op.max ?? Math.max(...vals) * 1.05;
  const x = v => (v - min) / (max - min) * 100, z = x(0);
  let h = `<div class="barras">`;
  for (const f of filas) {
    const seg = (v, cls, col) => { const a = Math.min(x(v), z), b = Math.max(x(v), z);
      return `<div class="barra ${cls} ${v < 0 ? "neg" : ""}" style="left:${a}%;width:${Math.max(b - a, .4)}%;background:${col}"></div>`; };
    h += `<div class="fila" data-tip="${esc(f.tip)}"><div class="et">${f.et}</div>
      <div class="pista doble">${min < 0 ? `<div class="cero" style="left:${z}%"></div>` : ""}
        ${seg(f.a, "b1", series[0])}${seg(f.b, "b2", series[1])}</div>
      <div class="val">${f.va}<small>${f.vb}</small></div></div>`;
  }
  el.innerHTML = h + `</div>` + (op.tabla || "");
}

function eje(marcas, x, txt) {
  return `<div class="eje">${marcas.map(t => `<span style="left:${x(t)}%">${txt(t)}</span>`).join("")}</div>`;
}

/* ---------- Puntos unidos (costa frente a interior) ---------- */
function mancuernas(el, filas, op) {
  const vals = filas.flatMap(f => [f.a, f.b]);
  const min = 0, max = Math.ceil(Math.max(...vals) / 2) * 2;
  const x = v => (v - min) / (max - min) * 100;
  let h = `<div class="barras apilar">`;
  for (const f of filas) {
    h += `<div class="fila" data-tip="${esc(f.tip)}"><div class="et">${f.et}</div>
      <div class="pista"><div class="union" style="left:${x(Math.min(f.a, f.b))}%;width:${Math.abs(x(f.a) - x(f.b))}%"></div>
        <div class="pt" style="left:${x(f.b)}%;background:${C.naranja}"></div>
        <div class="pt" style="left:${x(f.a)}%;background:${C.azul}"></div></div>
      <div class="val">${f.val}</div></div>`;
  }
  const ticks = [];
  for (let t = 0; t <= max; t += max > 10 ? 2 : 1) ticks.push(t);
  h += eje(ticks, x, t => num(t) + "\u00a0%");
  el.innerHTML = h + `</div>` + (op.tabla || "");
}

const K = D.kpis;

/* ---------- Portada ---------- */
$("portada-cifra").innerHTML = `<div class="grande">${num(K.mdape, 1)}&nbsp;%</div>
  <div class="que">de error mediano en viviendas que el modelo no había visto</div>
  <div class="det"><span><b>${num(K.viviendas)}</b>viviendas</span><span><b>${num(K.municipios)}</b>municipios</span><span><b>${K.provincias}</b>provincias</span></div>`;

/* ---------- KPIs ---------- */
const lin = D.modelos.find(m => m.modelo === "Regresión lineal");
const kpis = [
  {n: "Error mediano", c: num(K.mdape, 1) + "<small>%</small>", t: `MdAPE en prueba · regresión lineal: <b>${pct(K.mdape_lineal)}</b>`, d: 1},
  {n: "MAE", c: num(K.mae) + "<small>€</small>", t: `error absoluto medio, sobre un precio mediano de ${eur(K.precio_mediano)}`, d: 1},
  {n: "R²", c: num(K.r2_log, 3), t: `en escala logarítmica · en euros: <b>${num(K.r2, 3)}</b>`, d: 1},
  {n: "Aciertos ±20 %", c: num(K.dentro20, 1) + "<small>%</small>", t: "de las predicciones a menos de un 20 % del precio real"},
  {n: "Cobertura 80 %", c: num(K.cobertura80, 1) + "<small>%</small>", t: `del precio real dentro del intervalo · al 90 %: <b>${pct(K.cobertura90)}</b>`},
  {n: "Mejora del MAE", c: "−" + num(K.mejora_mae_base, 1) + "<small>%</small>", t: "frente al LightGBM con las variables iniciales"},
];
$("resumen").innerHTML = kpis.map(k => `<div class="kpi ${k.d ? "destacado" : ""}"><div class="nombre">${k.n}</div>
  <div class="cifra">${k.c}</div><div class="contexto">${k.t}</div></div>`).join("");

/* ---------- 01 Datos ---------- */
$("intro-datos").innerHTML = `<b>${num(K.viviendas)}</b> viviendas en venta de <b>${num(K.municipios)}</b> municipios de las ${K.provincias} provincias andaluzas, enriquecidas con distancias a la costa y a la capital, renta municipal, estadísticas del mercado y el texto del anuncio. Las métricas se calculan sobre un conjunto de prueba de ${num(D.n_prueba)} viviendas que el modelo no vio durante el entrenamiento.`;
const e0 = D.embudo[0].n;
$("clave-embudo").textContent = `Tras validar la ficha de cada anuncio y aplicar las reglas de limpieza se conserva el ${pct(D.embudo.at(-1).n / e0 * 100, 0)} de lo extraído.`;
$("g-embudo").innerHTML = D.embudo.map((e, i) => `<div class="etapa" data-tip="${esc(`<b>${e.etapa}</b><br>${num(e.n)} anuncios · ${pct(e.n / e0 * 100, 0)} del total`)}"
  style="width:${60 + 40 * e.n / e0}%;background:${["#7A7AD4", C.azul, C.uoc][i]}">
  <div><div class="t">${e.etapa}</div><div class="p">${i ? pct(e.n / e0 * 100, 0) + " del total" : "Punto de partida"}</div></div><div class="n">${num(e.n)}</div></div>`).join("");

const provs = [...D.provincias].sort((a, b) => b.n - a.n);
$("clave-prov").textContent = `${provs[0].provincia} y ${provs[1].provincia} concentran el ${num((provs[0].n + provs[1].n) / K.viviendas * 100, 0)} % de la muestra.`;
barras($("g-provincias"), provs.map(p => ({et: p.provincia, v: p.n, val: num(p.n),
  tip: `<b>${p.provincia}</b><br>${num(p.n)} viviendas · ${pct(p.n / K.viviendas * 100)} de la muestra`})));

const tp = D.tipos, tTot = tp["Pisos y otros"] + tp["Casas"];
$("g-tipos").innerHTML = `<div class="reparto">
  <div style="flex:${tp["Pisos y otros"]};background:${C.azul}" data-tip="${esc(`<b>Pisos y otros</b><br>${num(tp["Pisos y otros"])} viviendas`)}">${pct(tp["Pisos y otros"] / tTot * 100, 0)}</div>
  <div style="flex:${tp["Casas"]};background:${C.naranja}" data-tip="${esc(`<b>Casas</b><br>${num(tp["Casas"])} viviendas`)}">${pct(tp["Casas"] / tTot * 100, 0)}</div></div>
  <div class="leyenda" style="margin:0 0 14px"><span><i style="background:${C.azul}"></i>Pisos y otros · ${num(tp["Pisos y otros"])}</span><span><i style="background:${C.naranja}"></i>Casas · ${num(tp["Casas"])}</span></div>`;
$("g-minis").innerHTML = [
  [num(K.viviendas), "viviendas"], [num(K.municipios), "municipios"],
  [eur(K.precio_mediano), "precio mediano"], [num(D.n_prueba), "en prueba (20 %)"],
].map(([c, n]) => `<div class="mini"><div class="cifra">${c}</div><div class="nombre">${n}</div></div>`).join("");

/* ---------- 02 Modelos ---------- */
const mods = [...D.modelos].sort((a, b) => a.cv_mae - b.cv_mae);
const mejor = mods[0];
$("clave-modelos").textContent = `${mejor.modelo} obtiene el menor error (${eur(mejor.cv_mae)}), un ${num((1 - mejor.cv_mae / lin.cv_mae) * 100, 0)} % menos que la regresión lineal.`;
barras($("g-modelos"), mods.map(m => ({et: m.modelo, v: m.cv_mae, err: m.cv_mae_desv, val: eur(m.cv_mae),
  color: m === mejor ? C.uoc : C.gris,
  tip: `<b>${m.modelo}</b><br>MAE en validación cruzada: ${eur(m.cv_mae)}<br>Desviación entre particiones: ± ${eur(m.cv_mae_desv)}`})),
  {tabla: tablaDatos(["Modelo", "MAE CV", "Desv."], mods.map(m => [m.modelo, eur(m.cv_mae), eur(m.cv_mae_desv)]))});
$("tabla-modelos").innerHTML = `<thead><tr><th>Modelo</th><th>MdAPE</th><th>R² euros</th></tr></thead><tbody>${
  mods.map(m => `<tr class="${m === mejor ? "elegido" : ""}"><td>${m.modelo}${m === mejor ? '<span class="chip">elegido</span>' : ""}</td>
  <td>${pct(m.test_mdape)}</td><td>${num(m.test_r2, 3)}</td></tr>`).join("")}</tbody>`;

/* ---------- 03 Mejora ---------- */
const ev = D.evolucion, e1 = ev[0], eF = ev.at(-1);
$("clave-evolucion").textContent = `El MAE en prueba baja de ${eur(e1.test_mae)} a ${eur(eF.test_mae)} y el R² en euros sube de ${num(e1.test_r2, 3)} a ${num(eF.test_r2, 3)}.`;
$("g-pasos").innerHTML = ev.map((e, i) => `<div class="paso ${i === ev.length - 1 ? "final" : ""}"><div class="f">${i + 1}. ${e.fase}</div>
  <div class="m"><span>MdAPE</span><b>${pct(e.test_mdape)}</b></div><div class="m"><span>R² euros</span><b>${num(e.test_r2, 3)}</b></div></div>`).join("");
barrasDobles($("g-evolucion"), ev.map((e, i) => ({et: `${i + 1}. ${e.fase}`, a: e.cv_mae, b: e.test_mae,
  va: eur(e.cv_mae), vb: eur(e.test_mae),
  tip: `<b>${e.fase}</b><br>MAE validación cruzada: ${eur(e.cv_mae)}<br>MAE prueba: ${eur(e.test_mae)}<br>MdAPE prueba: ${pct(e.test_mdape)} · R² euros: ${num(e.test_r2, 3)}`})),
  [C.gris, C.azul], {tabla: tablaDatos(["Fase", "MAE CV", "MAE prueba", "MdAPE", "R²"],
    ev.map(e => [e.fase, eur(e.cv_mae), eur(e.test_mae), pct(e.test_mdape), num(e.test_r2, 3)]))});

const ab = D.ablacion, abMax = [...ab].slice(0, -1).sort((a, b) => a.cambio - b.cambio)[0];
$("clave-ablacion").textContent = `La geografía es el grupo que más aporta (${signo(abMax.cambio)}); los tres juntos reducen el error un ${num(-ab.at(-1).cambio, 1)} %.`;
const abMin = Math.floor(Math.min(...ab.map(a => a.cambio)) - 0.5);
barras($("g-ablacion"), ab.map((a, i) => ({et: a.grupo, v: a.cambio, val: signo(a.cambio),
  color: i === ab.length - 1 ? C.uoc : C.azul,
  tip: `<b>${a.grupo}</b><br>Cambio del MAE en validación cruzada: ${signo(a.cambio)}`})), {min: abMin, max: 0.6});

$("g-ablacion-minis").innerHTML = [[eur(e1.cv_mae), "MAE en validación cruzada con las variables iniciales"],
  [eur(ev[1].cv_mae), "MAE con geografía, texto y renta"]].map(([c, n]) =>
  `<div class="mini"><div class="cifra">${c}</div><div class="nombre">${n}</div></div>`).join("");

/* ---------- 04 Alternativas evaluadas ---------- */
const A = D.alternativas;
if (A && A.filas.length) {
  const fams = [...new Set(A.filas.map(f => f.familia))];
  const mejor = Math.min(...A.filas.map(f => f.cambio)), peor = Math.max(...A.filas.map(f => f.cambio));
  $("intro-alt").innerHTML = `Además del modelo final se probaron ${fams.length} familias de alternativas para reducir el error, en especial en los precios extremos. Todas se evaluaron con la misma validación cruzada; ninguna mejora de forma consistente, así que el modelo final no cambia.`;
  $("clave-alt").textContent = `Todas quedan entre un ${signo(mejor, 1)} y un ${signo(peor, 1)} de MAE: diferencias dentro del ruido de la validación cruzada o claramente peores.`;
  const lim = Math.ceil(Math.max(...A.filas.map(f => Math.abs(f.cambio))) * 2) / 2 + .5;
  barras($("g-alt"), A.filas.map(f => ({et: f.nombre, sub: f.familia, v: f.cambio, val: signo(f.cambio, 2),
    color: f.cambio < 0 ? C.azul : C.naranja,
    tip: `<b>${f.familia}</b><br>${f.nombre}<br>MAE: ${eur(f.mae_ref)} → ${eur(f.mae)}`
      + (f.r2 != null ? `<br>R² log: ${num(f.r2_ref, 4)} → ${num(f.r2, 4)}` : "")})), {min: -lim, max: lim, apilar: true,
    tabla: tablaDatos(["Familia", "Alternativa", "MAE ref.", "MAE", "Cambio", "R² log"],
      A.filas.map(f => [f.familia, f.nombre, eur(f.mae_ref), eur(f.mae), signo(f.cambio, 2), f.r2 != null ? num(f.r2, 4) : "—"]))});
} else document.getElementById("alternativas").hidden = true;

if (A && A.oraculo) {
  const o = A.oraculo;
  $("clave-oraculo").textContent = `Con un modelo por tramo de precio, si se supiera de antemano si la vivienda es barata, media o cara, el error bajaría un ${num(-o.mae, 0)} %. Pero ese tramo hay que predecirlo, y el clasificador no reconoce bien las viviendas extremas: con la información de los anuncios es difícil distinguir, por ejemplo, una vivienda de lujo.`;
  $("g-oraculo").innerHTML = [[num(o.r2_ref, 3), "un único LightGBM para todas las viviendas", ""],
    [num(o.r2_real, 3), "un LightGBM por tramo, con el tramo predicho", "tenue"],
    [num(o.r2, 3), "con el tramo real conocido (cota teórica)", "hueco"]]
    .map(([c, n, cl]) => `<div class="mini ${cl}"><div class="cifra">${c}</div><div class="nombre">${n}</div></div>`).join("");
} else if ($("g-oraculo")) $("g-oraculo").closest(".tarjeta").hidden = true;

$("clave-r2").innerHTML = `Las ${num(10)} viviendas con más error (el ${pct(K.top10_pct)} de la prueba, ninguna por debajo de ${eur(K.top10_precio_min)}) acumulan el ${num(K.top10_sse)} % del error al cuadrado. Por eso el R² en euros es más bajo que en escala logarítmica, que pesa igual un error relativo en un piso que en una villa.`;
$("g-r2").innerHTML = [[num(K.r2_log, 3), "R² en escala logarítmica"], [num(K.r2, 3), "R² en euros"]]
  .map(([c, n]) => `<div class="mini"><div class="cifra">${c}</div><div class="nombre">${n}</div></div>`).join("");

if (A && A.duan) {
  const dd = A.duan, nombres = {"sin corrección": "Sin corrección (modelo final)", "Duan global": "Duan global", "Duan por grupo": "Duan por grupo"};
  const mej = (k, mayor) => { const vs = dd.map(x => x[k]); return mayor ? Math.max(...vs) : Math.min(...vs); };
  const celda = (x, k, f, mayor) => `<td${x[k] === mej(k, mayor) ? ' style="font-weight:700;color:var(--uoc)"' : ""}>${f(x[k])}</td>`;
  $("tabla-duan").innerHTML = `<thead><tr><th>Predicción</th><th>R² euros</th><th>RMSE</th><th>MAE</th><th>MdAPE</th></tr></thead><tbody>${
    dd.map(x => `<tr><td>${nombres[x.variante]}${x.variante === "sin corrección" ? '<span class="chip">actual</span>' : ""}</td>
      ${celda(x, "r2", v => num(v, 3), true)}${celda(x, "rmse", eur)}${celda(x, "mae", eur)}${celda(x, "mdape", v => pct(v))}</tr>`).join("")}</tbody>`;
} else if ($("tabla-duan")) $("tabla-duan").closest(".tarjeta").hidden = true;

/* ---------- 05 Validez ---------- */
const V = D.validez || {};
if (V.comparables || V.espacial || V.texto) {
  $("intro-validez").textContent = "Unas buenas métricas solo sirven si la forma de obtenerlas es fiable. Por eso el modelo final se sometió a varias comprobaciones adicionales."
    + (V.duplicados ? ` Además, quitar de la prueba ${V.duplicados.n} viviendas casi idénticas a otras del entrenamiento solo sube el error mediano al ${pct(V.duplicados.mdape)}.` : "");
  if (V.comparables) {
    const c = V.comparables;
    $("clave-comparables").textContent = `El modelo reduce un ${num(c.mejora, 0)} % el error absoluto de multiplicar la superficie por el precio por m² de las viviendas comparables.`;
    $("g-comparables").innerHTML = [[eur(c.mae_ref), `superficie × €/m² de comparables · error mediano ${pct(c.mdape_ref)}`, "tenue"],
      [eur(c.mae), `modelo final · error mediano ${pct(c.mdape)}`, ""]]
      .map(([v, n, cl]) => `<div class="mini ${cl}"><div class="cifra">${v}</div><div class="nombre">${n}</div></div>`).join("");
  } else $("g-comparables").closest(".tarjeta").hidden = true;
  if (V.espacial) {
    const e = V.espacial, a = e[0], m = e[1];
    $("clave-espacial").textContent = `Con municipios que no ha visto, el error mediano sube del ${pct(a.mdape)} al ${pct(m.mdape)}, sobre todo en las capitales: es lo que cabe esperar en una zona nueva.`;
    $("tabla-espacial").innerHTML = `<thead><tr><th>Validación</th><th>MdAPE</th><th>R² log</th><th>R² cap.</th></tr></thead><tbody>${
      e.map(x => `<tr><td>${x.validacion}</td><td>${pct(x.mdape)}</td><td>${num(x.r2, 3)}</td><td>${num(x.r2_cap, 3)}</td></tr>`).join("")}</tbody>`;
  } else $("tabla-espacial").closest(".tarjeta").hidden = true;
  if (V.texto) {
    const t = V.texto;
    $("clave-fuga").textContent = "Uno de cada doce anuncios escribe su propio precio. Al tapar los importes, el resultado no cambia: la mejora no depende de esas cifras.";
    $("g-fuga").innerHTML = [[eur(t.mae), `con el texto original · R² log ${num(t.r2, 3)}`, ""],
      [eur(t.mae_sin), `con los importes tapados · R² log ${num(t.r2_sin, 3)}`, "tenue"]]
      .map(([v, n, cl]) => `<div class="mini ${cl}"><div class="cifra">${v}</div><div class="nombre">${n}</div></div>`).join("");
  } else $("g-fuga").closest(".tarjeta").hidden = true;
} else document.getElementById("validez").hidden = true;

/* ---------- 06 Variables ---------- */
const imp = D.importancia, top3 = imp.slice(0, 3).reduce((s, v) => s + v.valor, 0);
$("clave-importancia").textContent = `La superficie es la variable que más pesa; las tres primeras suman el ${num(top3, 0)} % de la influencia total.`;
barras($("g-importancia"), imp.map((v, i) => ({et: v.variable, v: v.valor, val: pct(v.valor), color: i < 3 ? C.uoc : C.azul,
  tip: `<b>${v.variable}</b><br>${pct(v.valor)} de la influencia total (SHAP)`})));

const eq = D.equipamiento;
$("clave-equip").textContent = `Una piscina eleva el precio predicho en torno a un ${num(eq[0].costa, 0)} %; el ascensor apenas influye.`;
barrasDobles($("g-equip"), eq.map(q => ({et: q.equipamiento, a: q.costa, b: q.interior, va: signo(q.costa), vb: signo(q.interior),
  tip: `<b>${q.equipamiento}</b><br>Costa: ${signo(q.costa)}<br>Interior: ${signo(q.interior)}`})), [C.azul, C.naranja], {min: -1});

/* ---------- 06 Fiabilidad ---------- */
$("intro-fiabilidad").innerHTML = `Cada predicción va acompañada de un intervalo de predicción, calibrado con los residuos fuera de muestra del entrenamiento. En prueba, el ${pct(K.cobertura80)} de los precios reales cae dentro del intervalo del 80 % y el ${pct(K.cobertura90)} dentro del 90 %: la cobertura global es la prevista. Por segmentos es menor en los extremos de precio, donde el modelo se equivoca más.`;
const qs = D.quintiles;
$("clave-sesgo").textContent = `El modelo tiende al centro: sobreestima las viviendas más baratas (${signo(qs[0].sesgo)}) y subestima las más caras (${signo(qs.at(-1).sesgo)}).`;
const sMax = Math.ceil(Math.max(...qs.map(q => Math.abs(q.sesgo))) + 1);
barras($("g-sesgo"), qs.map(q => ({et: q.q, sub: q.rango, v: q.sesgo, val: signo(q.sesgo),
  color: q.sesgo > 0 ? C.naranja : C.azul,
  tip: `<b>${q.q} · ${q.rango}</b><br>Sesgo mediano: ${signo(q.sesgo)}<br>Error mediano: ${pct(q.mdape)}`})), {min: -sMax, max: sMax,
  tabla: tablaDatos(["Quintil", "Rango", "Sesgo", "MdAPE"], qs.map(q => [q.q, q.rango, signo(q.sesgo), pct(q.mdape)]))});

$("clave-cobertura").textContent = `Se cumple en los quintiles centrales (≈85 %) pero cae en los extremos: ${pct(qs[0].cobertura)} en el más barato y ${pct(qs.at(-1).cobertura)} en el más caro.`;
barras($("g-cobertura"), qs.map(q => ({et: q.q, sub: q.rango, v: q.cobertura, val: pct(q.cobertura),
  color: q.cobertura < 80 ? C.claro : C.azul,
  tip: `<b>${q.q} · ${q.rango}</b><br>Cobertura del intervalo del 80 %: ${pct(q.cobertura)}`})), {max: 100, ref: 80});

const ep = D.segmentos_prov;
$("clave-provincias-err").textContent = `Del ${pct(ep[0].mdape)} de ${ep[0].segmento} al ${pct(ep.at(-1).mdape)} de ${ep.at(-1).segmento}: el error es mayor en Córdoba y Jaén, mercados de interior con precios bajos y muy heterogéneos.`;
barras($("g-err-prov"), ep.map(p => ({et: p.segmento, v: p.mdape, val: pct(p.mdape), color: p.mdape > K.mdape ? C.claro : C.azul,
  tip: `<b>${p.segmento}</b><br>Error porcentual mediano: ${pct(p.mdape)}<br>Global: ${pct(K.mdape)}`})), {ref: K.mdape});
$("g-err-prov").insertAdjacentHTML("beforeend", `<div class="leyenda" style="margin:10px 0 0"><span><i class="linea"></i>Error mediano global (${pct(K.mdape)})</span></div>`);

const an = D.anchura;
$("clave-anchura").textContent = `Para un piso típico el precio real suele estar entre un ${num(-an.piso_otros[0], 0)} % por debajo y un ${num(an.piso_otros[1], 0)} % por encima de la predicción; en las casas, el margen es mayor.`;
(() => {
  const lo = -40, hi = 50, x = v => (v - lo) / (hi - lo) * 100;
  const fila = (et, r, col) => `<div class="fila" data-tip="${esc(`<b>${et}</b><br>Intervalo del 80 %: de ${signo(r[0])} a ${signo(r[1])} sobre la predicción`)}">
    <div class="et">${et}</div><div class="pista" style="height:30px"><div class="cero" style="left:${x(0)}%"></div>
    <div class="rango" style="left:${x(r[0])}%;width:${x(r[1]) - x(r[0])}%;background:${col}"></div></div>
    <div class="val">${signo(r[0], 0)} / ${signo(r[1], 0)}</div></div>`;
  $("g-anchura").innerHTML = `<div class="barras apilar">${fila("Pisos y otros", an.piso_otros, C.azul)}${fila("Casas", an.casa, C.naranja)}
    ${eje([-40, -20, 0, 20, 40], x, t => t ? signo(t, 0) : "0")}</div>`;
})();
const st = D.segmentos_tipo;
$("g-err-tipo").innerHTML = [["Pisos y otros", st["Pisos y otros"]], ["Casas", st["Casas"]]].map(([n, v]) =>
  `<div class="mini"><div class="cifra">${pct(v)}</div><div class="nombre">error mediano · ${n.toLowerCase()}</div></div>`).join("");

/* ---------- 07 Territorio ---------- */
$("intro-territorio").innerHTML = `La muestra se reparte casi a partes iguales entre la costa (${num(D.n_costa)} viviendas a menos de 10 km del mar) y el interior (${num(D.n_interior)}). El modelo es el mismo, pero no mira lo mismo en cada zona.`;
mancuernas($("g-territorio"), D.territorio.map(t => ({et: t.variable, a: t.costa, b: t.interior,
  val: `<span style="color:${t.costa > t.interior ? C.azul : C.naranja}">${signo(t.costa - t.interior)}</span><small>costa − interior</small>`,
  tip: `<b>${t.variable}</b><br>Costa: ${pct(t.costa)} · Interior: ${pct(t.interior)}`})),
  {tabla: tablaDatos(["Variable", "Costa", "Interior"], D.territorio.map(t => [t.variable, pct(t.costa), pct(t.interior)]))});

$("nota-metodo").innerHTML = `Métricas sobre el conjunto de prueba (${num(D.n_prueba)} viviendas, 20 % de la muestra, estratificado) salvo las marcadas como validación cruzada. Modelo final: LightGBM con variables de texto, geografía y renta, más una corrección por <i>embeddings</i> del texto e intervalos de predicción empíricos (cuantiles de los residuos fuera de muestra por tipo de vivienda, inspirados en la predicción conformal). Importancias calculadas con SHAP.`;

/* ---------- Tooltip (ratón y táctil) ---------- */
const tip = $("tip");
let fijo = null;
function mostrar(el, x, y) {
  tip.innerHTML = el.dataset.tip; tip.classList.add("ver");
  const r = tip.getBoundingClientRect(), w = innerWidth, h = innerHeight;
  let l = x + 14, t = y + 14;
  if (l + r.width > w - 8) l = Math.max(8, x - r.width - 14);
  if (t + r.height > h - 8) t = y - r.height - 14;
  tip.style.left = l + "px"; tip.style.top = t + "px";
}
function ocultar() { tip.classList.remove("ver"); document.querySelectorAll(".foco").forEach(e => e.classList.remove("foco")); fijo = null; }
document.addEventListener("pointermove", ev => {
  if (ev.pointerType !== "mouse") return;
  const el = ev.target.closest("[data-tip]");
  if (el && el.dataset.tip) mostrar(el, ev.clientX, ev.clientY); else if (!fijo) tip.classList.remove("ver");
});
document.addEventListener("click", ev => {
  const el = ev.target.closest("[data-tip]");
  if (!el || !el.dataset.tip || el === fijo) { ocultar(); return; }
  ocultar(); fijo = el; el.classList.add("foco"); mostrar(el, ev.clientX, ev.clientY);
});
addEventListener("scroll", () => { if (fijo) ocultar(); }, {passive: true});

/* ---------- Sección activa en la navegación ---------- */
const enlaces = [...document.querySelectorAll("nav.secciones a.sec")];
const obs = new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  enlaces.forEach(a => a.classList.toggle("activo", a.getAttribute("href") === "#" + e.target.id));
  const act = enlaces.find(a => a.classList.contains("activo"));
  if (act) { const n = act.parentElement, izq = act.offsetLeft - n.offsetLeft;
    if (izq < n.scrollLeft || izq + act.offsetWidth > n.scrollLeft + n.clientWidth) n.scrollTo({left: izq - 16, behavior: "smooth"}); }
}), {rootMargin: "-45% 0px -50% 0px"});
["resumen", "datos", "modelos", "mejora", "alternativas", "variables", "fiabilidad", "territorio"].forEach(id => obs.observe($(id)));
</script>
</body>
</html>
'''


def main():
    datos = datos_panel()
    html = PLANTILLA.replace("__DATOS__", json.dumps(datos, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(FICHERO), exist_ok=True)
    with open(FICHERO, "w", encoding="utf-8") as f:
        f.write(html)
    k = datos["kpis"]
    print(f"Panel guardado en {FICHERO}")
    print(f"  MdAPE {k['mdape']} % · MAE {k['mae']:,.0f} € · R² {k['r2']} · cobertura 80 % {k['cobertura80']} %")
    print("Para el mapa enlazado (docs/mapa.html): python src/mapa_predicciones.py --publico")


if __name__ == "__main__":
    main()
