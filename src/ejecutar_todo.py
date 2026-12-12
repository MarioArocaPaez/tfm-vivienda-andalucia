"""
Ejecuta en orden el flujo de datos y modelado del trabajo, desde los ficheros de
Fotocasa ya descargados hasta el modelo final (flujo principal). Con --completo se
ejecutan además los experimentos complementarios, las comprobaciones de validez y
la generación del panel y el mapa, de modo que se reproducen todos los resultados
de la memoria.

El scraping no se incluye: depende de la web en el momento de la extracción y tarda
días (ver scrapers/ y el README). Los embeddings del texto se calculan solo si no
existen, porque requieren descargar un modelo de lenguaje (~470 MB). Los embeddings
de los modelos E5 base y large (experimento_texto.py) no se calculan aquí por su
coste (hasta ~1,5 h): si existen, se usan.

Uso, desde la raíz del repositorio:
    python src/ejecutar_todo.py                    # flujo principal (≈ 1,5–2 h en un portátil)
    python src/ejecutar_todo.py --completo         # además, experimentos, validez y productos (≈ +40 min)
    python src/ejecutar_todo.py --desde modelado   # a partir de un paso
    python src/ejecutar_todo.py --solo limpieza    # un único paso
    python src/ejecutar_todo.py --lista            # muestra los pasos

Tras ejecutarlo, los notebooks (notebooks/01 a 04) leen los resultados generados.
"""

import argparse
import os
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBEDDINGS = os.path.join(RAIZ, "data", "procesado", "embeddings_descripcion.npz")

PASOS = [
    ("mivau", "Tablas del MIVAU (compraventas y valor medio)", ["src/procesar_mivau.py"]),
    ("combinar", "Unión de los datos de provincias y capitales", ["src/combinar_fotocasa.py"]),
    ("enriquecer", "Integración con INE y MIVAU por municipio", ["src/enriquecer_fotocasa.py"]),
    ("limpieza", "Limpieza del conjunto de datos", ["src/limpieza.py"]),
    ("modelado", "Modelo base: ajuste con Optuna y evaluación", ["src/modelado.py", "--pruebas", "40"]),
    ("ampliado", "Modelo ampliado (texto, geografía, renta)",
     ["src/modelado.py", "--pruebas", "40", "--grupos", "texto", "geo", "renta"]),
    ("ablacion", "Ablación por grupos de variables", ["src/ablacion_variables.py", "--grupos", "texto", "geo", "renta"]),
    ("embeddings", "Embeddings del texto (solo si no existen)", ["src/embeddings_texto.py"]),
    ("redes", "Redes neuronales: MLP y corrección por texto", ["src/redes_neuronales.py"]),
    ("final", "Modelo final e intervalos de predicción", ["src/modelo_final.py"]),
]
# Experimentos complementarios, comprobaciones de validez y productos (solo con --completo)
COMPLEMENTARIOS = [
    ("vecinos", "Experimento: precio de las viviendas cercanas", ["src/experimento_vecinos.py"]),
    ("tramos", "Experimento: modelos por tramo de precio", ["src/experimento_tramos.py"]),
    ("clusters", "Experimento: clústeres de viviendas", ["src/experimento_clusters.py"]),
    ("texto", "Experimento: modelos de lenguaje más grandes (si hay embeddings)", ["src/experimento_texto.py"]),
    ("duan", "Corrección de Duan", ["src/experimento_duan.py"]),
    ("sin_importes", "Embeddings con los importes tapados (solo si no existen)",
     ["src/embeddings_texto.py", "--sin-importes"]),
    ("validez", "Validez: fuga por el texto y validación espacial", ["src/experimento_validez.py"]),
    ("auditoria", "Validez: referencia por m², errores, intervalos, sesgo y duplicados", ["src/auditoria.py"]),
    ("mapa", "Mapa interactivo (docs/mapa.html)", ["src/mapa_predicciones.py"]),
    ("panel", "Panel de resultados (docs/index.html)", ["src/dashboard.py"]),
    ("exportar", "Copia de los resultados agregados a resultados/", ["src/exportar_resultados.py"]),
]
TODOS = PASOS + COMPLEMENTARIOS
NOMBRES = [p[0] for p in TODOS]
OMITIR_SI_EXISTE = {"embeddings": EMBEDDINGS,
                    "sin_importes": os.path.join(RAIZ, "data", "procesado", "embeddings_descripcion_sin_importes.npz")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grupo = ap.add_mutually_exclusive_group()
    grupo.add_argument("--desde", choices=NOMBRES, help="empezar en este paso")
    grupo.add_argument("--solo", choices=NOMBRES, help="ejecutar solo este paso")
    ap.add_argument("--completo", action="store_true",
                    help="incluir los experimentos complementarios, la validez y los productos")
    ap.add_argument("--lista", action="store_true", help="mostrar los pasos y salir")
    args = ap.parse_args()

    if args.lista:
        for i, (nombre, desc, _) in enumerate(TODOS, 1):
            extra = "  [--completo]" if i > len(PASOS) else ""
            print(f"{i:2d}. {nombre:12s} {desc}{extra}")
        return

    lista = TODOS if args.completo or (args.desde and args.desde not in [p[0] for p in PASOS]) else PASOS
    if args.solo:
        pasos = [p for p in TODOS if p[0] == args.solo]
    else:
        pasos = lista[[p[0] for p in lista].index(args.desde):] if args.desde else lista

    inicio_total = time.time()
    for nombre, desc, comando in pasos:
        if nombre in OMITIR_SI_EXISTE and os.path.exists(OMITIR_SI_EXISTE[nombre]) and args.solo != nombre:
            print(f"\n=== {nombre}: {desc} -> ya existen, se omite")
            continue
        print(f"\n=== {nombre}: {desc}", flush=True)
        t0 = time.time()
        resultado = subprocess.run([sys.executable, *comando], cwd=RAIZ)
        if resultado.returncode != 0:
            sys.exit(f"\nError en el paso '{nombre}'. Corrígelo y reanuda con: "
                     f"python src/ejecutar_todo.py --desde {nombre}")
        print(f"=== {nombre} completado en {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nFlujo completado en {(time.time() - inicio_total) / 60:.1f} min")


if __name__ == "__main__":
    main()
