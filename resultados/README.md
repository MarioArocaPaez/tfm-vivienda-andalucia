# Resultados agregados del TFM

Tablas generadas por los scripts de `src/` (copiadas con `python src/exportar_resultados.py`)
para poder comprobar las cifras de la memoria sin los datos de Fotocasa, que no se
distribuyen. No contienen información de viviendas individuales.

| Carpeta o fichero | Contenido |
|---|---|
| `resultados_modelos.csv`, `hiperparametros.json`, `historial_optuna.csv`, `espacios_busqueda.csv` | Modelos con las variables iniciales (`src/modelado.py`) |
| `ablacion_*.csv`, `error_por_segmento.csv` | Ablación de variables y error por segmentos del modelo inicial |
| `texto_geo_renta/` | Modelos con las variables ampliadas, redes neuronales y experimentos (vecinas, tramos, clústeres, texto) |
| `modelo_final/` | Cuantiles de los intervalos (con y sin texto) y corrección de Duan |
| `auditoria/` | Comprobaciones de validez: referencia por €/m², distribución del error, intervalos por segmentos, sesgo de selección, casi duplicados, fuga por el texto y validación espacial |

La versión correspondiente a la entrega M3 está marcada con la etiqueta `m3` del repositorio.
