"""
Copia a resultados/ (carpeta publicada en el repositorio) los resultados agregados
del trabajo: métricas, hiperparámetros, cuantiles de los intervalos y tablas de los
experimentos y de las comprobaciones de validez.

Permite comprobar las cifras de la memoria sin los datos de Fotocasa, que no se
distribuyen. Solo se copian tablas agregadas: se excluye cualquier fichero con
información de viviendas individuales (identificadores, precios o predicciones por
anuncio), y el script falla si alguna tabla copiada tuviera una columna de ese tipo.

Uso, desde la raíz del repositorio (segundos):
    python src/exportar_resultados.py
"""

import os
import shutil

import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGEN = os.path.join(RAIZ, "data", "procesado", "resultados")
DESTINO = os.path.join(RAIZ, "resultados")

# Ficheros con una fila por vivienda: no se publican
EXCLUIR_PREFIJOS = ("predicciones_",)
COLUMNAS_INDIVIDUALES = {"id_anuncio", "id_hash", "enlace", "latitud", "longitud", "precio_eur"}
MAX_FILAS = 500  # una tabla con más filas probablemente tiene una fila por vivienda

LEEME = """# Resultados agregados del TFM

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
"""


def main():
    copiados = []
    for carpeta, _, ficheros in os.walk(ORIGEN):
        for f in sorted(ficheros):
            if not f.endswith((".csv", ".json")) or f.startswith(EXCLUIR_PREFIJOS):
                continue
            origen = os.path.join(carpeta, f)
            if f.endswith(".csv"):
                tabla = pd.read_csv(origen, encoding="utf-8-sig")
                if set(tabla.columns) & COLUMNAS_INDIVIDUALES:
                    raise ValueError(f"{f} contiene columnas individuales: {set(tabla.columns) & COLUMNAS_INDIVIDUALES}")
                if len(tabla) > MAX_FILAS:
                    raise ValueError(f"{f} tiene {len(tabla)} filas: parece una tabla por vivienda, no se publica")
            destino = os.path.join(DESTINO, os.path.relpath(origen, ORIGEN))
            os.makedirs(os.path.dirname(destino), exist_ok=True)
            shutil.copy2(origen, destino)
            copiados.append(os.path.relpath(destino, RAIZ))
    with open(os.path.join(DESTINO, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(LEEME)
    print("\n".join(copiados))
    print(f"\n{len(copiados)} ficheros copiados en {os.path.relpath(DESTINO, RAIZ)}/")


if __name__ == "__main__":
    main()
