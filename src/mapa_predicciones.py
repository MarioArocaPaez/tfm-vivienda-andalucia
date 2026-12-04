"""
Mapa interactivo de las predicciones del modelo final.

Sitúa en un mapa de Andalucía todas las viviendas de la muestra con su precio real
y el precio predicho por el modelo final. Todas las predicciones son fuera de
muestra:
- conjunto de prueba: predicción del modelo final entrenado con todo el entrenamiento;
- conjunto de entrenamiento: predicción de la validación cruzada (cada vivienda la
  predice un modelo que no la ha visto).

Cada punto se colorea según el error (naranja: el modelo la sobrestima; azul: la
infravalora; gris: error inferior al 10 %). Al pulsarlo se muestran sus datos, el
precio real, el predicho y el intervalo de predicción del 80 %.

El mapa contiene datos de los anuncios extraídos, que no se publican (ver README),
así que se genera en local, en una carpeta que git ignora. Se abre con cualquier
navegador (necesita conexión para cargar el mapa base).

Uso, desde la raíz del repositorio (después de python src/modelo_final.py):
    python src/mapa_predicciones.py

Salida:
    data/procesado/resultados/modelo_final/mapa_predicciones.html
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo_final import SALIDA, grupo_vivienda, intervalo  # noqa: E402
from preprocesado import DATOS  # noqa: E402

FICHERO = os.path.join(SALIDA, "mapa_predicciones.html")
UMBRAL_ACIERTO = 0.10  # |error| por debajo del cual el punto se pinta en gris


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
        ])
    return salida


PLANTILLA = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Predicciones del modelo final · Vivienda en Andalucía</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root { --azul:#2A78D6; --naranja:#EB6834; --gris:#9A9893; --texto:#1F1E1C; --suave:#6B6964; --borde:#E4E2DD; }
  * { box-sizing: border-box; }
  html, body { margin:0; height:100%; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color:var(--texto); }
  #mapa { position:absolute; inset:0; }
  .panel { position:absolute; z-index:1000; top:12px; left:12px; width:300px; max-height:calc(100% - 24px); overflow:auto;
           background:#fff; border:1px solid var(--borde); border-radius:10px; padding:14px 16px; box-shadow:0 2px 10px rgba(0,0,0,.08); }
  h1 { font-size:15px; margin:0 0 4px; }
  .sub { font-size:12px; color:var(--suave); margin:0 0 12px; line-height:1.4; }
  label { display:block; font-size:12px; color:var(--suave); margin:10px 0 4px; }
  select { width:100%; padding:6px 8px; border:1px solid var(--borde); border-radius:6px; font-size:13px; background:#fff; }
  .botones { display:flex; gap:4px; }
  .botones button { flex:1; padding:6px 4px; font-size:12px; border:1px solid var(--borde); background:#fff; border-radius:6px; cursor:pointer; color:var(--texto); }
  .botones button.activo { background:var(--texto); color:#fff; border-color:var(--texto); }
  .leyenda { margin-top:14px; font-size:12px; }
  .leyenda div { display:flex; align-items:center; gap:8px; margin:4px 0; }
  .punto { width:10px; height:10px; border-radius:50%; display:inline-block; flex:none; }
  .resumen { margin-top:14px; padding-top:12px; border-top:1px solid var(--borde); font-size:12px; display:grid; grid-template-columns:1fr auto; gap:4px 8px; }
  .resumen b { font-variant-numeric: tabular-nums; text-align:right; }
  .ficha { font-size:13px; min-width:230px; }
  .ficha h2 { font-size:14px; margin:0 0 2px; }
  .ficha .tit { font-size:12px; color:var(--suave); margin:0 0 8px; }
  .ficha table { width:100%; border-collapse:collapse; font-variant-numeric: tabular-nums; }
  .ficha td { padding:2px 0; }
  .ficha td:last-child { text-align:right; font-weight:600; }
  .ficha .sep td { border-top:1px solid var(--borde); padding-top:6px; }
  .etq { display:inline-block; font-size:11px; padding:1px 6px; border-radius:10px; background:#F1F0EC; color:var(--suave); margin-right:4px; }
  .ficha a { font-size:12px; color:var(--azul); }
  .barra { position:relative; height:8px; background:#F1F0EC; border-radius:4px; margin:10px 0 4px; }
  .barra .int { position:absolute; top:0; bottom:0; background:#D6E6F8; border-radius:4px; }
  .barra .marca { position:absolute; top:-3px; width:3px; height:14px; border-radius:2px; }
  .barra-leyenda { font-size:11px; color:var(--suave); display:flex; justify-content:space-between; }
</style>
</head>
<body>
<div id="mapa"></div>
<div class="panel">
  <h1>Precio real frente a precio predicho</h1>
  <p class="sub">Modelo final (LightGBM ampliado con corrección por texto). Todas las predicciones son fuera de muestra. Pulsa una vivienda para ver sus datos.</p>
  <label for="f-prov">Provincia</label>
  <select id="f-prov"></select>
  <label for="f-tipo">Tipo de vivienda</label>
  <select id="f-tipo"></select>
  <label>Conjunto</label>
  <div class="botones" id="f-conj">
    <button data-v="todos" class="activo">Todos</button>
    <button data-v="1">Prueba</button>
    <button data-v="0">Entrenamiento</button>
  </div>
  <div class="leyenda">
    <div><span class="punto" style="background:var(--naranja)"></span>Sobrestimada (predicho &gt; real en más de un 10 %)</div>
    <div><span class="punto" style="background:var(--gris)"></span>Error menor del 10 %</div>
    <div><span class="punto" style="background:var(--azul)"></span>Infravalorada (predicho &lt; real en más de un 10 %)</div>
  </div>
  <div class="resumen" id="resumen"></div>
</div>
<script>
const D = __DATOS__;
const UMBRAL = __UMBRAL__;
const fmt = n => n == null ? "—" : n.toLocaleString("es-ES", {maximumFractionDigits: 0});
const eur = n => n == null ? "—" : fmt(n) + " €";
const pct = x => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x * 100).toLocaleString("es-ES", {maximumFractionDigits: 1}) + " %";
const color = e => e > UMBRAL ? "#EB6834" : e < -UMBRAL ? "#2A78D6" : "#9A9893";

const mapa = L.map("mapa", {preferCanvas: true, zoomControl: false}).setView([37.35, -4.6], 8);
L.control.zoom({position: "topright"}).addTo(mapa);
// Mapa base gris de Esri (sin clave de API; funciona también abriendo el HTML como archivo local)
const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/";
L.tileLayer(ESRI + "World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
  attribution: "Mapa base &copy; Esri, HERE, Garmin, &copy; colaboradores de OpenStreetMap", maxZoom: 16
}).addTo(mapa);
// Nombres de lugares por encima de los puntos, para orientarse
mapa.createPane("etiquetas"); mapa.getPane("etiquetas").style.zIndex = 650; mapa.getPane("etiquetas").style.pointerEvents = "none";
L.tileLayer(ESRI + "World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", {pane: "etiquetas", maxZoom: 16}).addTo(mapa);

function ficha(v) {
  const [lat, lon, prov, mun, tipo, sup, hab, ban, real, pred, lo, hi, prueba, estado, titulo, enlace] = v;
  const e = pred / real - 1, dentro = real >= lo && real <= hi;
  const min = Math.min(lo, real, pred), max = Math.max(hi, real, pred), pos = x => ((x - min) / (max - min) * 100).toFixed(1) + "%";
  return `<div class="ficha">
    <h2>${mun} <span style="font-weight:400;color:#6B6964">(${prov})</span></h2>
    <p class="tit">${titulo || ""}</p>
    <span class="etq">${tipo}</span><span class="etq">${prueba ? "prueba" : "entrenamiento"}</span>${estado && estado !== "Desconocido" ? `<span class="etq">${estado}</span>` : ""}
    <table style="margin-top:8px">
      <tr><td>Superficie</td><td>${fmt(sup)} m²</td></tr>
      <tr><td>Habitaciones / baños</td><td>${hab ?? "—"} / ${ban ?? "—"}</td></tr>
      <tr class="sep"><td>Precio real</td><td>${eur(real)}</td></tr>
      <tr><td>Precio predicho</td><td>${eur(pred)}</td></tr>
      <tr><td>Error</td><td style="color:${color(e)}">${pct(e)}</td></tr>
      <tr><td>Intervalo 80 %</td><td>${fmt(lo)} – ${fmt(hi)} €</td></tr>
    </table>
    <div class="barra"><div class="int" style="left:${pos(lo)};width:calc(${pos(hi)} - ${pos(lo)})"></div>
      <div class="marca" style="left:${pos(real)};background:#1F1E1C" title="Precio real"></div>
      <div class="marca" style="left:${pos(pred)};background:${color(e)}" title="Precio predicho"></div></div>
    <div class="barra-leyenda"><span>▮ real (negro) · predicho (color)</span><span>${dentro ? "dentro del intervalo" : "fuera del intervalo"}</span></div>
    ${enlace ? `<p style="margin:8px 0 0"><a href="${enlace}" target="_blank" rel="noopener">Ver anuncio original ↗</a></p>` : ""}
  </div>`;
}

const capa = L.layerGroup().addTo(mapa);
const puntos = D.map(v => {
  const m = L.circleMarker([v[0], v[1]], {radius: 4.5, weight: 0.6, color: "#fff", fillColor: color(v[9] / v[8] - 1), fillOpacity: 0.85});
  m.bindPopup(() => ficha(v), {maxWidth: 320});
  m.datos = v;
  return m;
});

const filtro = {prov: "todas", tipo: "todos", conj: "todos"};
function opciones(id, valores, todo) {
  const s = document.getElementById(id);
  s.innerHTML = `<option value="${todo}">Todas</option>` + valores.map(x => `<option>${x}</option>`).join("");
  if (todo === "todos") s.options[0].textContent = "Todos";
}
opciones("f-prov", [...new Set(D.map(v => v[2]))].sort(), "todas");
opciones("f-tipo", [...new Set(D.map(v => v[4]))].sort(), "todos");

function mediana(a) { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }
function actualizar() {
  capa.clearLayers();
  const vis = puntos.filter(p => {
    const v = p.datos;
    return (filtro.prov === "todas" || v[2] === filtro.prov) && (filtro.tipo === "todos" || v[4] === filtro.tipo)
        && (filtro.conj === "todos" || String(v[12]) === filtro.conj);
  });
  vis.forEach(p => capa.addLayer(p));
  const d = vis.map(p => p.datos), err = d.map(v => v[9] / v[8] - 1);
  const mae = d.reduce((s, v) => s + Math.abs(v[9] - v[8]), 0) / (d.length || 1);
  const cob = d.filter(v => v[8] >= v[10] && v[8] <= v[11]).length / (d.length || 1);
  document.getElementById("resumen").innerHTML = d.length ? `
    <span>Viviendas</span><b>${fmt(d.length)}</b>
    <span>Error absoluto medio</span><b>${eur(mae)}</b>
    <span>Error porcentual mediano</span><b>${(mediana(err.map(Math.abs)) * 100).toLocaleString("es-ES", {maximumFractionDigits: 1})} %</b>
    <span>Dentro del intervalo 80 %</span><b>${(cob * 100).toLocaleString("es-ES", {maximumFractionDigits: 1})} %</b>
    <span>Sobrestimadas / infravaloradas</span><b>${fmt(err.filter(e => e > UMBRAL).length)} / ${fmt(err.filter(e => e < -UMBRAL).length)}</b>`
    : "<span>Sin viviendas con estos filtros</span><b></b>";
}
document.getElementById("f-prov").onchange = e => {
  filtro.prov = e.target.value; actualizar();
  const sel = capa.getLayers();
  if (sel.length) mapa.fitBounds(L.latLngBounds(sel.map(m => m.getLatLng())), {padding: [40, 40], paddingTopLeft: [330, 40]});
};
document.getElementById("f-tipo").onchange = e => { filtro.tipo = e.target.value; actualizar(); };
document.querySelectorAll("#f-conj button").forEach(b => b.onclick = () => {
  document.querySelectorAll("#f-conj button").forEach(x => x.classList.remove("activo"));
  b.classList.add("activo"); filtro.conj = b.dataset.v; actualizar();
});
actualizar();
// Encuadre inicial: todas las viviendas, dejando sitio al panel de la izquierda
mapa.fitBounds(L.latLngBounds(puntos.map(m => m.getLatLng())), {paddingTopLeft: [330, 30], paddingBottomRight: [30, 30]});
</script>
</body>
</html>
"""


def main():
    df = cargar()
    html = (PLANTILLA.replace("__DATOS__", json.dumps(registros(df), ensure_ascii=False, separators=(",", ":")))
                     .replace("__UMBRAL__", str(UMBRAL_ACIERTO)))
    with open(FICHERO, "w", encoding="utf-8") as f:
        f.write(html)
    n_prueba = int((df["conjunto"] == "prueba").sum())
    print(f"Mapa con {len(df):,} viviendas ({n_prueba:,} de prueba) guardado en {FICHERO}")
    print("Ábrelo con el navegador (necesita conexión para el mapa base).")


if __name__ == "__main__":
    main()
