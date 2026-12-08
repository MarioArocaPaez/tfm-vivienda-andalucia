"""
Representación del texto de los anuncios con un modelo de lenguaje (embeddings).

Las 14 palabras clave de variables_extra.py solo capturan una parte de lo que dice
la descripción. Aquí cada anuncio (título + descripción) se convierte en un vector
de 384 números con un modelo de lenguaje preentrenado multilingüe
(intfloat/multilingual-e5-small, ~470 MB). Textos con significado parecido
("reformado con calidades de lujo", "reforma integral de alta gama") quedan cerca
en ese espacio aunque no compartan palabras.

El cálculo se hace una sola vez y se guarda; el modelo de precios usa después ese
fichero, sin necesidad de volver a cargar el modelo de lenguaje.

Requiere (solo para este paso):
    pip install sentence-transformers

Uso, desde la raíz del repositorio (la primera vez descarga el modelo):
    python src/embeddings_texto.py                  # e5-small (el del modelo final)
    python src/embeddings_texto.py --modelo base    # e5-base, 768 dimensiones (~1,1 GB)
    python src/embeddings_texto.py --modelo large   # e5-large, 1024 dimensiones (~2,2 GB)

Los modelos base y large se usan en src/experimento_texto.py para comprobar si un
modelo de lenguaje más grande mejora la corrección por texto.

Salida:
    data/procesado/embeddings_descripcion.npz         (small: id_anuncio + matriz n x 384)
    data/procesado/embeddings_descripcion_base.npz    (base)
    data/procesado/embeddings_descripcion_large.npz   (large)
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRADA = os.path.join(RAIZ, "data", "procesado", "fotocasa_andalucia_limpio.csv")
MODELOS = {"small": "intfloat/multilingual-e5-small", "base": "intfloat/multilingual-e5-base",
           "large": "intfloat/multilingual-e5-large"}
MODELO = MODELOS["small"]
LOTE = {"small": 32, "base": 16, "large": 8}


def fichero(tamano="small"):
    """Ruta del fichero de embeddings de cada tamaño de modelo."""
    sufijo = "" if tamano == "small" else f"_{tamano}"
    return os.path.join(RAIZ, "data", "procesado", f"embeddings_descripcion{sufijo}.npz")


SALIDA = fichero("small")
LONGITUD_MAXIMA = 512  # tokens; cubre la gran mayoría de descripciones


def main():
    from sentence_transformers import SentenceTransformer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", choices=list(MODELOS), default="small", help="tamaño del modelo E5 (por defecto small)")
    args = ap.parse_args()
    nombre, salida = MODELOS[args.modelo], fichero(args.modelo)

    df = pd.read_csv(ENTRADA, usecols=["id_anuncio", "titulo", "descripcion"], dtype={"id_anuncio": str})
    # Los modelos E5 esperan el prefijo "passage: " en los textos a representar
    textos = ("passage: " + df["titulo"].fillna("") + ". " + df["descripcion"].fillna("")).tolist()

    print(f"Cargando {nombre}...")
    modelo = SentenceTransformer(nombre, device="cpu")
    modelo.max_seq_length = LONGITUD_MAXIMA

    print(f"Calculando embeddings de {len(textos)} anuncios (puede tardar varios minutos)...")
    inicio = time.time()
    # Ordenar por longitud acelera mucho el cálculo por lotes en CPU
    orden = np.argsort([len(t) for t in textos])
    vectores = modelo.encode([textos[i] for i in orden], batch_size=LOTE[args.modelo], show_progress_bar=True,
                             normalize_embeddings=True, convert_to_numpy=True)
    emb = np.empty_like(vectores)
    emb[orden] = vectores

    np.savez_compressed(salida, id_anuncio=df["id_anuncio"].to_numpy(), embeddings=emb.astype(np.float32),
                        modelo=np.array(nombre))
    print(f"Guardado {salida}: {emb.shape} en {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()
