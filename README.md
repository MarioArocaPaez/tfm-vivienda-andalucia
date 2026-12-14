# Predicción de precios de vivienda en Andalucía mediante aprendizaje automático

[![TFM](https://img.shields.io/badge/TFM-UOC%20%C2%B7%20M%C3%A1ster%20en%20Ciencia%20de%20Datos-0072CE)](https://www.uoc.edu)
![Estado](https://img.shields.io/badge/estado-en%20desarrollo-orange)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32)
![XGBoost](https://img.shields.io/badge/XGBoost-2E7D32)
![CatBoost](https://img.shields.io/badge/CatBoost-2E7D32)
![Optuna](https://img.shields.io/badge/Optuna-4A6FA5)
![SHAP](https://img.shields.io/badge/SHAP-4A6FA5)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Selenium](https://img.shields.io/badge/Selenium-43B02A?logo=selenium&logoColor=white)

## Descripción

Este repositorio contiene el código desarrollado para el Trabajo Fin de Máster (TFM) del Máster Universitario en Ciencia de Datos de la Universitat Oberta de Catalunya (UOC).

El objetivo principal del proyecto es analizar y predecir el precio de oferta de viviendas en Andalucía mediante técnicas de análisis de datos y aprendizaje automático. Para ello, se combinan datos a nivel de inmueble procedentes de portales inmobiliarios con fuentes estadísticas oficiales que permiten incorporar información del contexto territorial, socioeconómico y del mercado de la vivienda.

El trabajo se plantea como un estudio reproducible de extremo a extremo: adquisición de datos, depuración, integración de fuentes, análisis exploratorio, ingeniería de variables, entrenamiento y evaluación de modelos, e interpretación de resultados.

## Objetivos

El objetivo general es estudiar hasta qué punto el precio de oferta de una vivienda en Andalucía puede explicarse y predecirse a partir de tres grandes grupos de variables:

1. Características propias del inmueble: superficie, número de habitaciones, baños, tipo de vivienda, planta, ascensor, terraza, piscina, aparcamiento, estado, antigüedad y otros atributos disponibles.
2. Localización: provincia, municipio, zona y, cuando sea posible, información geográfica derivada de coordenadas.
3. Contexto externo: variables socioeconómicas, demográficas, territoriales y de actividad del mercado inmobiliario procedentes de fuentes oficiales.

Entre las preguntas de investigación que orientan el trabajo se encuentran:

- ¿Qué variables tienen mayor capacidad explicativa sobre el precio de oferta de una vivienda?
- ¿Cuánto aporta la localización frente a las características físicas del inmueble?
- ¿Existen diferencias relevantes entre provincias, municipios y otras unidades territoriales?
- ¿Hasta qué punto mejora la predicción al incorporar variables socioeconómicas y de mercado?
- ¿Qué modelos ofrecen el mejor equilibrio entre capacidad predictiva e interpretabilidad?

## Ámbito geográfico

El estudio se centra en Andalucía y contempla sus ocho provincias:

- Almería
- Cádiz
- Córdoba
- Granada
- Huelva
- Jaén
- Málaga
- Sevilla

La intención es trabajar con el mayor nivel de granularidad territorial que resulte metodológicamente defendible y compatible con las distintas fuentes utilizadas.

## Fuentes de datos

### Fotocasa

Los anuncios inmobiliarios constituyen la fuente principal a nivel de inmueble. A partir de ellos se obtienen variables como:

- precio de oferta;
- superficie;
- precio por metro cuadrado;
- habitaciones y baños;
- tipo de vivienda;
- ubicación;
- planta;
- ascensor;
- terraza y balcón;
- garaje o aparcamiento;
- piscina;
- jardín;
- aire acondicionado y calefacción;
- trastero;
- estado y antigüedad, cuando están disponibles;
- descripción del anuncio;
- agencia o anunciante;
- coordenadas geográficas, cuando pueden obtenerse de forma fiable;
- información sobre disponibilidad del anuncio.

Es importante señalar que el precio observado en Fotocasa es un **precio de oferta**, no un precio efectivo de compraventa. Esta distinción se mantiene durante todo el análisis y condiciona la interpretación de los resultados.

### Ministerio de Vivienda y Agenda Urbana (MIVAU)

Se utilizan datos oficiales del mercado de vivienda para aportar contexto sobre la actividad inmobiliaria. Las tablas se descargan del [Boletín Online del MIVAU](https://apps.fomento.gob.es/BoletinOnline2/?nivel=2&orden=34000000), apartado *Transacciones inmobiliarias (compraventa)*:

| Tabla | Contenido | Uso en el TFM |
|---|---|---|
| 2.3 | Transacciones de vivienda nueva por municipios | Actividad del mercado local |
| 2.4 | Transacciones de vivienda de segunda mano por municipios | Actividad del mercado local |
| 3.3.1 | Valor medio de las transacciones de vivienda libre nueva (provincias) | Referencia de precio de transacción |
| 3.3.2 | Valor medio de las transacciones de vivienda libre de segunda mano (provincias) | Referencia de precio de transacción |

Esta fuente permite complementar los precios de oferta observados en los anuncios con indicadores del mercado real de compraventas: número de compraventas del municipio en los cuatro últimos trimestres publicados, su ratio por cada 1.000 habitantes y el valor medio de compraventa de la provincia.

### Instituto Nacional de Estadística (INE)

Se utilizan las *Cifras oficiales de población de los municipios españoles: Revisión del Padrón Municipal* ([detalle municipal](https://www.ine.es/dynt3/inebase/es/index.htm?padre=525)), una tabla por provincia, con la población a 1 de enero de 2025. Además de la población, aportan el **código INE** de cada municipio, que se utiliza como clave para cruzar Fotocasa, INE y MIVAU, ya que los nombres de municipio no coinciden siempre entre fuentes.

Del *Atlas de Distribución de Renta de los Hogares* (ADRH) se toma la **renta neta media por persona** de cada municipio en 2024, el último año publicado. INEbase ofrece el detalle municipal como un único fichero nacional (tabla 30824, *Indicadores de renta media y mediana* por municipios, distritos y secciones; unos 400 MB). Se reduce a las filas municipales de Andalucía con:

```bash
python src/variables_extra.py --extraer-renta ruta/a/30824.csv
```

que genera `data/externos/ine/renta/adrh_andalucia_municipios.csv` (3 MB). El fichero original no hace falta conservarlo.

### Línea de costa

`data/externos/geo/costa_andalucia.geojson` contiene la línea de costa del litoral andaluz y los tramos limítrofes del Algarve y Murcia, sin la costa africana. Procede de Natural Earth (escala 1:10 millones, paquete npm `world-atlas` 2.0.2), recortada y simplificada. Se usa para calcular la distancia de cada vivienda a la costa. Al ser un fichero pequeño de dominio público, se incluye en el repositorio.

### Instituto de Estadística y Cartografía de Andalucía (IECA)

El IECA constituye una fuente adicional para variables municipales y territoriales de Andalucía, incluyendo información demográfica, socioeconómica y geográfica.

### Otras fuentes

En función de la disponibilidad y utilidad metodológica, podrán incorporarse otras fuentes públicas relacionadas con turismo, territorio, catastro o accesibilidad geográfica.

## Adquisición de datos de Fotocasa

La adquisición de anuncios se realiza mediante Python utilizando principalmente Selenium y BeautifulSoup.

El proceso está dividido en dos fases.

### 1. Extracción de listados

Los scripts provinciales navegan por las páginas de resultados y realizan, entre otras, las siguientes tareas:

- descubrimiento automático de municipios;
- subdivisión de búsquedas grandes en zonas o subzonas;
- navegación de contenido dinámico con Selenium;
- scroll progresivo para capturar anuncios cargados dinámicamente;
- acumulación de anuncios aunque el DOM virtualice tarjetas;
- deduplicación por identificador de anuncio o URL;
- almacenamiento periódico de checkpoints;
- reanudación de ejecuciones interrumpidas;
- reinicio periódico del navegador para reducir problemas de estabilidad;
- registro de errores técnicos;
- diagnóstico de cobertura comparando, cuando es posible, los resultados declarados por el portal con los anuncios observados.

### 2. Enriquecimiento de detalle

Posteriormente se visita la ficha individual de cada anuncio para obtener variables adicionales que no siempre aparecen en los listados.

Antes de aceptar una ficha como válida se comprueba que corresponde al anuncio esperado mediante distintas señales, entre ellas:

- identificador del anuncio;
- título;
- precio;
- superficie;
- número de habitaciones.

También se detectan expresamente los anuncios que han dejado de estar disponibles para evitar mezclar datos del anuncio original con inmuebles recomendados por el portal.

### 3. Extracción específica de capitales de provincia

En la extracción provincial, cuando transcurre tiempo entre el listado y la consulta de detalle, una parte de los anuncios ya no está disponible al visitar su ficha. Además, las capitales, al dividirse en muchas zonas, eran las más expuestas a fallos del navegador, por lo que quedaron poco representadas.

Para ellas se utiliza un scraper específico (`scraper_capitales.py`) que:

- recorre las zonas (distritos) de cada capital;
- extrae el listado de una zona y visita **inmediatamente** las fichas de detalle de sus anuncios, de modo que apenas transcurren minutos entre ambas fases;
- reparte la muestra entre zonas mediante un cupo por zona, para no concentrarla en los primeros distritos recorridos;
- fija un objetivo de anuncios con detalle validado por capital;
- reinicia el navegador y reintenta la misma zona si la sesión se cae;
- guarda cada anuncio en el momento y permite reanudar la ejecución.

La salida tiene exactamente las mismas columnas que la del scraper de detalle, por lo que ambas se combinan después en un único conjunto de datos.

## Integración de fuentes

Los scripts de `src` preparan el conjunto de datos de análisis:

1. `procesar_mivau.py`: convierte las tablas Excel del MIVAU en CSV ordenados. Cada fichero se identifica por el número de tabla que aparece en su título.
2. `combinar_fotocasa.py`: une los anuncios con detalle de la extracción provincial y de la de capitales, eliminando duplicados (prevalece el detalle validado y, a igualdad, la extracción más reciente).
3. `enriquecer_fotocasa.py`: asigna a cada anuncio el código INE de su municipio y añade población, actividad del mercado y valor medio de transacción. Genera además una tabla de correspondencia entre municipios de Fotocasa e INE para documentar el cruce.

Algunas decisiones de integración:

- Las zonas o urbanizaciones que Fotocasa presenta como municipio (por ejemplo, Sotogrande o Montequinto) se asignan a su municipio oficial.
- Como referencia del MIVAU se usa el valor medio de vivienda nueva cuando el anuncio es de obra nueva o tiene menos de un año, y el de segunda mano en el resto.
- No se incorporan datos del Catastro: la referencia catastral aparece en una proporción mínima de anuncios, y cruzar por proximidad podría asignar a una vivienda los datos de otra cercana.

## Limpieza

`src/limpieza.py` genera el conjunto de datos de análisis a partir del enriquecido. Aplica, en orden, las siguientes reglas y registra en `informe_limpieza.csv` cuántos anuncios elimina cada una:

| # | Regla | Motivo |
|---|---|---|
| 1 | Solo anuncios con detalle validado | Criterio acordado con el tutor |
| 2 | Municipio identificado (código INE) | Elimina un pseudo-municipio de navegación del portal |
| 3 | Sin fincas rústicas | Superficies y precios no comparables con vivienda urbana |
| 4 | Sin subastas, nudas propiedades ni viviendas ocupadas | El precio no refleja el mercado libre |
| 5 | Sin viviendas ocupadas o sin posesión según el texto del anuncio | Mismo criterio que la regla 4, cuando la situación solo consta en la descripción |
| 6 | Con precio y superficie | Variable objetivo y principal predictora |
| 7 | Precio entre 20.000 € y 5.000.000 € | Errores de precio y casos singulares |
| 8 | Superficie entre 15 y 1.500 m² | Superficies imposibles o de parcela |
| 9 | Precio por m² entre 200 y 20.000 € | Incoherencias entre precio y superficie |
| 10 | Hasta 15 habitaciones y 10 baños | Valores imposibles |
| 11 | Sin duplicados | Misma vivienda publicada varias veces (mismas características y descripción) |

El resultado son 6.763 viviendas.

Además, normaliza las variables:

- **Equipamiento**: una característica se considera presente si figura en el listado o en la ficha de detalle, ya que cada fuente la recoge de forma incompleta.
- **Planta**: se convierte a número (bajo = 0, sótano = −1) aceptando solo formas inequívocas; el valor "+15 planta", que el portal usa como relleno, se trata como desconocido.
- **Estado, antigüedad y orientación**: los valores no informados se codifican como categoría propia ("Desconocido"); la antigüedad se resume además en años (punto medio del intervalo).
- **Tipo de vivienda**: los anuncios sin tipo se clasifican a partir del título.

Las columnas `precio_m2` y `bajada_precio_eur` se conservan como informativas, pero derivan del precio y no deben usarse como predictoras.

## Análisis exploratorio

`notebooks/01_analisis_exploratorio.ipynb` analiza el conjunto de datos limpio y guarda sus figuras en `doc/figuras/eda/` para la memoria. Principales conclusiones:

- El precio tiene una fuerte asimetría (coeficiente 4,4) que el logaritmo corrige casi por completo (0,1), por lo que se modelará `log_precio`.
- La provincia no basta para explicar el precio: en todas salvo Málaga la capital es más cara que el resto, y la costa concentra los precios más altos.
- Pisos y casas difieren en nivel de precio por m², pero la relación entre precio y superficie tiene casi la misma pendiente en ambos grupos, lo que permite un único modelo con el tipo de vivienda como variable.
- Las variables más asociadas al precio son los baños, el valor medio de compraventa del MIVAU y la superficie; la actividad del mercado y la población aportan información de localización.
- La antigüedad tiene una relación no lineal con el precio (los pisos de cascos históricos vuelven a encarecerse), lo que favorece a los modelos basados en árboles.

## Modelado

`src/preprocesado.py` fija las variables del modelo y una partición entrenamiento/prueba 80/20 estratificada por provincia (`data/procesado/particion.csv`): 5.401 viviendas de entrenamiento y 1.362 de prueba. La variable objetivo es `log_precio`. Las variables que describen el anuncio y no la vivienda (número de fotos, longitud de la descripción, bajada de precio) se excluyen del modelo principal y se evalúan aparte.

`src/modelado.py` ajusta los hiperparámetros de cada modelo con Optuna y evalúa el modelo final una única vez sobre prueba:

- **Búsqueda:** muestreador TPE, 40 pruebas por modelo, validación cruzada de 5 particiones sobre entrenamiento.
- **Criterio de ajuste y selección:** RMSE de log(precio), que es la función de pérdida con la que se entrenan los modelos.
- **Métricas reportadas:** todas en la escala original (euros), tras revertir la transformación logarítmica: MAE, RMSE, MAPE, MdAPE y R². Se calculan tanto en validación cruzada como en prueba.
- **Rangos de búsqueda:** cada ejecución los guarda en `resultados/espacios_busqueda.csv`, generados del propio código. El notebook 02 los muestra junto al valor elegido para cada modelo.

| Modelo | MAE (CV) | R² (CV) | MAE (prueba) | RMSE (prueba) | MdAPE (prueba) | R² (prueba) |
|---|---|---|---|---|---|---|
| **LightGBM** | **78.091 €** | **0,752** | **81.199 €** | **180.857 €** | **16,4 %** | **0,738** |
| XGBoost | 78.642 € | 0,743 | 79.169 € | 177.459 € | 16,3 % | 0,748 |
| CatBoost | 78.863 € | 0,752 | 82.957 € | 182.761 € | 16,9 % | 0,732 |
| Random Forest | 83.405 € | 0,714 | 85.821 € | 195.224 € | 17,6 % | 0,695 |
| Regresión lineal | 101.042 € | 0,644 | 104.681 € | 220.438 € | 23,0 % | 0,611 |

Los tres modelos de *boosting* están prácticamente empatados. LightGBM se selecciona por tener el menor error en validación cruzada. El R² en euros es moderado porque lo dominan las pocas viviendas de más de un millón de euros; por eso se acompaña de métricas relativas (MdAPE).

`notebooks/02_modelado.ipynb` analiza los resultados:

- **Hiperparámetros:** tabla de rangos y valores elegidos, y convergencia de Optuna. Los valores que quedan en el borde de su rango son límites naturales, como regularización nula o `min_samples_leaf = 1`.
- **Segmentos:** el error es mayor en casas (19,9 %) que en pisos (14,5 %), y apenas varía entre capitales y resto de municipios. La principal limitación es la regresión hacia la media: se sobrestiman las viviendas más baratas (+16 %) y se infravaloran las más caras (−15 %).
- **Variables del anuncio:** no mejoran el modelo, lo que confirma su exclusión.
- **Explicabilidad (SHAP):** la superficie, los baños, la ubicación, el valor medio del MIVAU, la piscina y el garaje son las variables más influyentes. El tipo de vivienda apenas contribuye por sí mismo: la diferencia entre casas y pisos se recoge a través de la parcela, el jardín o la localización.

Para reproducir:

```bash
python src/preprocesado.py
python src/modelado.py --pruebas 40
```

### Variables adicionales para los extremos de precio

Para corregir la regresión hacia la media, `src/variables_extra.py` define tres grupos de variables que se activan con `preparar(grupos=...)`:

- **texto:** 13 indicadores extraídos del título y la descripción mediante expresiones regulares: vistas al mar, primera línea, playa, lujo, piscina desbordante, golf, spa, ático, a estrenar, reformado, a reformar, cueva e inversión. Se eligieron analizando los residuos fuera de muestra del modelo base, solo en entrenamiento.
- **geo:** distancia a la costa y a la capital de provincia, calculadas a partir de las coordenadas.
- **renta:** renta neta media por persona del municipio (INE, ADRH).

```bash
python src/modelado.py --pruebas 40 --grupos texto geo renta   # salida en resultados/texto_geo_renta/
python src/ablacion_variables.py --grupos texto geo renta      # aportación de cada grupo
```

### Experimento descartado: precio de las viviendas cercanas

`src/experimento_vecinos.py` comprueba si añadir el precio por m² de las viviendas más cercanas (5, 10 y 25 vecinas, también solo del mismo tipo) mejora el LightGBM ampliado. Las variables se calculan dentro de cada pliegue de la validación cruzada para no filtrar el precio. No hay mejora apreciable (RMSE log 0,2832 → 0,2820; MAE y R² en euros algo peores), tampoco reajustando los hiperparámetros: el modelo ya recoge el nivel de precios de la zona con las coordenadas, la distancia a la costa y el contexto municipal, así que estas variables no se incorporan.

```bash
python src/experimento_vecinos.py              # ~1 min
python src/experimento_vecinos.py --reajustar  # incluye el reajuste con Optuna (~8 min)
```

### Experimento descartado: modelos por tramo de precio

`src/experimento_tramos.py` prueba a separar las viviendas en baratas, medias y caras (fronteras en los percentiles 10/90, 15/85 y 20/80): un clasificador asigna el tramo y un LightGBM entrenado solo con ese tramo predice el precio, eligiendo el tramo más probable o ponderando los tres regresores por su probabilidad. No mejora al LightGBM ampliado entrenado con todas las viviendas (R² logarítmico en validación cruzada 0,863 frente a 0,851–0,857). Con el tramo real conocido de antemano (oráculo, no utilizable) el R² logarítmico subiría a 0,90, pero el clasificador solo reconoce entre el 61 % y el 77 % de las viviendas de los tramos extremos: el límite está en la información de las variables para distinguir una vivienda de lujo, no en la forma del modelo.

```bash
python src/experimento_tramos.py   # ~4 min
```

### Experimento: modelo de lenguaje más grande para el texto

`src/experimento_texto.py` repite la corrección por texto del modelo final con los embeddings de modelos E5 más grandes (`multilingual-e5-base`, 768 dimensiones, y `multilingual-e5-large`, 1024) para comprobar si captan mejor lo que dice el anuncio. En cada partición entrena una sola vez el LightGBM y ajusta una ridge por cada conjunto de embeddings; con e5-small reproduce exactamente las cifras del modelo final.

```bash
python src/embeddings_texto.py --modelo base    # embeddings con e5-base (~15-30 min en CPU)
python src/embeddings_texto.py --modelo large   # embeddings con e5-large (~45-90 min en CPU)
python src/experimento_texto.py                 # compara los que existan (~2 min)
```

Ni e5-base ni e5-large mejoran de forma consistente (R² logarítmico en validación cruzada 0,8675, 0,8681 y 0,8682; en prueba 0,870 con los tres), así que se mantiene e5-small, mucho más ligero.

### Experimento: corrección de Duan al volver a euros

El modelo predice log(precio) y exp() devuelve la media geométrica condicional del precio (la mediana solo si los residuos en log son simétricos), que queda por debajo de su media. `src/experimento_duan.py` aplica la corrección de Duan (*smearing*): multiplica las predicciones por la media de exp(residuo), estimada con los residuos fuera de muestra, de forma global o por grupo (casas y pisos y otros). No reentrena nada.

| Prueba | R² euros | RMSE | MAE | MdAPE |
|---|---|---|---|---|
| Sin corrección (mediana) | 0,780 | 165.888 € | 73.322 € | 15,1 % |
| Duan global (×1,041) | 0,788 | 162.643 € | 73.804 € | 15,5 % |
| Duan por grupo (casas ×1,059, pisos ×1,029) | 0,791 | 161.693 € | 73.730 € | 15,8 % |

Como es de esperar, al estimar la media mejoran las métricas cuadráticas y empeoran algo las absolutas. El modelo final mantiene la mediana como predicción puntual (coherente con el MAE, el MdAPE y los intervalos por cuantiles), y la corrección de Duan se documenta como la estimación adecuada cuando interesa el precio medio o el R² en euros.

```bash
python src/experimento_duan.py   # segundos
```

### Experimento descartado: clústeres de viviendas como variable

`src/experimento_clusters.py` agrupa las viviendas con k-medias y añade al LightGBM ampliado el número de clúster o las distancias a los centros. El número de clústeres se elige con el coeficiente de silueta (k = 2…20, dentro de cada partición), y como sensibilidad se prueban 5, 10 y 20. La silueta elige k = 2 en todas las particiones, pero con un coeficiente de solo 0,11: no hay grupos bien separados. No mejora con ninguna k (R² logarítmico en validación cruzada de 0,854–0,864 frente a 0,863 de referencia).

```bash
python src/experimento_clusters.py   # ~4 min
```

### Comprobaciones de validez

`src/auditoria.py` (segundos, sin reentrenar) responde a las preguntas que un evaluador puede hacer sobre la validez de los resultados:

- **Referencia por comparables:** superficie × mediana del €/m² de las viviendas de entrenamiento del mismo municipio y tipo. En prueba: MAE 124.950 € y MdAPE 25,8 %, frente a 73.322 € y 15,1 % del modelo final (−41 % de MAE).
- **Distribución del error:** el 36 % de las viviendas de prueba con error < 10 %, el 62 % < 20 % y el 79 % < 30 %; percentil 90 del 43,8 %.
- **Intervalos por segmentos:** cobertura del 80 % en conjunto, pero del 65 % por debajo de 100 mil € y del 54 % por encima de 1 M€.
- **Sesgo de selección:** los anuncios que perdieron la ficha de detalle son algo más baratos (mediana de 215.000 € frente a 240.000 €) y más a menudo pisos, con el mismo €/m² mediano.
- **Casi duplicados** entre entrenamiento y prueba (misma ficha ±5 % y texto casi idéntico): 63 viviendas; sin ellas, el MdAPE pasa del 15,1 % al 15,7 %.

`src/experimento_validez.py` comprueba que la corrección por texto no aprovecha el precio escrito en la descripción (embeddings recalculados con los importes tapados) y compara la validación cruzada aleatoria con una espacial, por municipio y por bloques de 20 km. Tapar los importes apenas cambia el resultado (MAE 71.552 € frente a 71.561 €; R² log 0,867 en ambos casos): no se observa una dependencia relevante de los importes detectados y tapados. En municipios no vistos el error sube (MdAPE del 15,5 % al 20,2 %; R² log de 0,867 a 0,799), sobre todo en las capitales.

```bash
python src/auditoria.py                          # segundos
python src/embeddings_texto.py --sin-importes    # ~5-10 min
python src/experimento_validez.py                # ~10 min
```

### Redes neuronales

`src/redes_neuronales.py` evalúa dos usos de redes neuronales sobre el mejor modelo ampliado:

- **MLP** con las mismas variables. No supera a LightGBM (MAE en validación cruzada de 83.621 € frente a 72.296 €), y combinarlo con LightGBM tampoco aporta, porque sus errores están correlados en un 0,85.
- **Corrección por texto.** Un modelo de lenguaje multilingüe (`multilingual-e5-small`) convierte el título y la descripción en un vector de 384 dimensiones (`src/embeddings_texto.py`). A partir de ese vector, una regresión ridge predice el error del modelo tabular y lo corrige. Mejora en las 5 particiones de validación cruzada y, sobre todo, en las viviendas caras.

```bash
python -m pip install sentence-transformers   # solo para calcular los embeddings
python src/embeddings_texto.py                # una vez, ~10 min en CPU
python src/redes_neuronales.py                # ~3 min
```

### Resultados de la mejora

`notebooks/03_mejora_variables.ipynb` reúne la comparación, la ablación y las redes neuronales:

| LightGBM | MAE (CV) | R² (CV) | MAE (prueba) | RMSE (prueba) | MdAPE (prueba) | R² (prueba) |
|---|---|---|---|---|---|---|
| Modelo base | 78.091 € | 0,752 | 81.199 € | 180.857 € | 16,4 % | 0,738 |
| Modelo ampliado | 72.296 € | 0,783 | 74.836 € | 173.765 € | 14,7 % | 0,758 |
| **Ampliado + corrección por texto (final)** | **71.551 €** | **0,797** | **73.322 €** | **165.888 €** | **15,1 %** | **0,780** |

- **Por grupo de variables:** geografía y texto reducen el MAE de validación cruzada en torno a un 4 % y un 3 % respectivamente, y sus efectos se suman. La renta municipal aporta poco (≈1 %), porque es en gran parte redundante con el contexto municipal que ya tenía el modelo.
- **Distancia a la costa:** es la cuarta variable más importante. Estar a menos de 1 km supone en torno a un +17 % de precio.
- **Corrección por texto:** mejora sobre todo las viviendas caras, cuyo sesgo pasa de −13,6 % a −11,1 %. En los tramos centrales la MdAPE empeora ligeramente.
- **Limitación que persiste:** la regresión hacia la media se reduce, pero sigue siendo notable (en torno a ±12 % en los extremos). Depende de información que el anuncio no describe, como calidades, reformas o el margen de negociación.

### Interpretabilidad y robustez del modelo final

`src/modelo_final.py` construye el modelo final (LightGBM ampliado más la corrección por texto) y calcula **intervalos de predicción empíricos** con los cuantiles de sus residuos fuera de muestra, inspirados en la predicción conformal (no es el procedimiento CV+ formal, así que no se presupone una garantía teórica de cobertura: se evalúa en prueba). Guarda cuantiles para el modelo con texto y para el modelo sin texto, que usa `predecir.py` cuando una vivienda no tiene descripción. Guarda también el modelo ajustado en `models/modelo_final.joblib`. `notebooks/04_interpretabilidad_y_robustez.ipynb` completa la evaluación:

- **Explicaciones locales (SHAP):** descomposición de la predicción de viviendas concretas. Los mayores errores se dan en viviendas atípicas para su ubicación, que el modelo acerca al nivel de precios de su entorno.
- **Diferencias territoriales:** los factores principales son comunes, pero en el interior pesa más el contexto municipal (actividad del mercado, población, renta) y en la costa la posición y la intensidad turística.
- **Robustez estadística:** intervalos de confianza *bootstrap* de las métricas y comparación pareada entre modelos. La mejora del modelo final sobre el base es significativa (−7.877 € de MAE, IC 95 % [−11.093 ; −4.467]). LightGBM y XGBoost son estadísticamente indistinguibles.
- **Intervalos de predicción:** cobertura en prueba del 79,6 % (nivel 80 %) y del 91,0 % (nivel 90 %). Para un piso, el intervalo del 80 % va de −25 % a +33 % del precio predicho; para una casa, de −32 % a +47 %.

```bash
python src/modelo_final.py   # ~1 min, no reentrena la búsqueda de hiperparámetros
```

### Predicción de nuevas viviendas

`src/predecir.py` usa el modelo final para estimar el precio de oferta de cualquier vivienda andaluza a partir de los datos de su anuncio. Solo hay que indicar las características de la vivienda; el contexto municipal (INE, MIVAU, renta), las distancias, los indicadores de texto y la corrección por texto se calculan igual que en el entrenamiento. Devuelve el precio estimado, los intervalos de predicción del 80 % y el 90 % y los factores que más pesan en la estimación (SHAP).

```bash
python src/predecir.py ejemplos/viviendas.json              # una vivienda (objeto JSON) o varias (lista)
python src/predecir.py ejemplos/viviendas.json --sin-texto  # sin el modelo de lenguaje
```

```python
from predecir import Predictor
p = Predictor()
r = p.predecir({"provincia": "Sevilla", "municipio": "Dos Hermanas", "tipo_vivienda": "piso",
                "superficie_m2": 95, "habitaciones": 3, "banos": 2,
                "latitud": 37.2836, "longitud": -5.9209, "piscina": True})
r["precio"], r["intervalo_80"], r["factores"]
```

Datos obligatorios: `provincia`, `municipio` y `superficie_m2`. Las coordenadas son muy recomendables. El resto (habitaciones, baños, planta, antigüedad en años o con la categoría del portal, estado, orientación, equipamiento, título y descripción) es opcional; lo que no se indica se trata como en un anuncio que no lo informa. Si el municipio no estaba en la muestra de entrenamiento, el resultado lleva un aviso de extrapolación.

Se ha comprobado que, aplicado a los anuncios del conjunto de prueba, reproduce exactamente las variables y las predicciones de `modelo_final.py`. Necesita el modelo entrenado (`models/modelo_final.joblib`) y las fuentes oficiales descargadas en `data/externos/`; la corrección por texto requiere además `sentence-transformers`.

### Mapa interactivo de las predicciones

`src/mapa_predicciones.py` genera un mapa de Andalucía con todas las viviendas de la muestra. Los puntos se colorean, a elección, por la precisión de la predicción (error absoluto por debajo del 10 %, del 10 al 20 %, del 20 al 35 % o por encima), por si el precio real cae dentro del intervalo del 80 % o por la dirección del error (sobrestimada o infravalorada); la leyenda muestra cuántas viviendas hay en cada categoría. Al pulsar una vivienda se abre una ficha con sus detalles (superficie, habitaciones, baños y estado), el precio real, el predicho, la mediana de la zona (precio mediano de las 20 viviendas más cercanas, calculado con las coordenadas reales), el intervalo del 80 % dibujado en una regla y un apartado «¿Por qué este precio?» con las cuatro variables que más suben o bajan su precio respecto al precio típico de la muestra (el punto de partida de SHAP, la predicción media del modelo, por lo que es casi igual en todas las viviendas). Cada vivienda se explica con el modelo que hizo su predicción: el final para el conjunto de prueba y el de su partición de validación cruzada para el de entrenamiento, de modo que la referencia y los efectos reproducen exactamente el precio predicho. El cálculo tarda alrededor de un minuto la primera vez y se guarda en `explicaciones_shap.csv` (`--recalcular` lo fuerza). El panel lateral permite buscar un municipio, filtrar por provincia, tipo de vivienda y conjunto, elegir el mapa base (OpenStreetMap en color, gris o satélite) y resume las métricas de las viviendas visibles. Comparte la identidad visual del panel de resultados. Todas las predicciones son fuera de muestra: la del modelo final para el conjunto de prueba y la de validación cruzada para el de entrenamiento.

```bash
python src/mapa_predicciones.py            # -> data/procesado/resultados/modelo_final/mapa_predicciones.html
python src/mapa_predicciones.py --servir   # además lo sirve en la red local para verlo en el móvil
```

El mapa se adapta al móvil: el panel pasa a ser una hoja inferior desplegable y los puntos se pueden pulsar con el dedo. En Android se puede abrir el HTML directamente; el iPhone, en cambio, muestra los HTML con un previsualizador que no ejecuta JavaScript, así que hay que abrirlo en Safari con la dirección que indica `--servir` (móvil y ordenador en la misma wifi). El servidor solo da acceso al mapa, no al resto de ficheros.

El mapa completo contiene los anuncios extraídos, que no se publican, así que se genera en local y git lo ignora.

**Versión pública:** [marioarocapaez.github.io/tfm-vivienda-andalucia/mapa.html](https://marioarocapaez.github.io/tfm-vivienda-andalucia/mapa.html). Es una versión anonimizada, publicada con GitHub Pages desde `docs/mapa.html`: no incluye el título ni el enlace de los anuncios, y las coordenadas se llevan a una cuadrícula de ~1 km con un desplazamiento aleatorio dentro de cada celda, de modo que no se puede localizar el anuncio original. Se regenera con `python src/mapa_predicciones.py --publico`.

### Panel de resultados

`src/dashboard.py` genera un panel web con los resultados clave del trabajo, pensado para la presentación: indicadores principales (MdAPE, MAE, R², cobertura de los intervalos), el embudo de datos, la comparación de algoritmos, la evolución del modelo y el estudio de ablación, las alternativas evaluadas (los experimentos `experimento_*.py` que hayan ejecutado, la diferencia entre el R² logarítmico y en euros y la corrección de Duan), la importancia de las variables (SHAP), la fiabilidad de las predicciones por segmento y las diferencias entre la costa y el interior. Todas las cifras se calculan a partir de los resultados guardados por los scripts anteriores y solo se publican agregados. Su estilo se inspira en la identidad visual de la UOC (azules corporativos #000078 y #73EDFF) y usa la tipografía libre Barlow, incluida en `docs/fuentes/`. No depende de librerías externas y se adapta al móvil.

```bash
python src/dashboard.py   # -> docs/index.html
```

Se publica en la raíz de GitHub Pages, [marioarocapaez.github.io/tfm-vivienda-andalucia](https://marioarocapaez.github.io/tfm-vivienda-andalucia/), con enlaces al mapa y al repositorio.

### Ejecución completa

`src/ejecutar_todo.py` ejecuta en orden el flujo principal, desde los datos de Fotocasa ya descargados hasta el modelo final (≈ 1,5–2 h en un portátil). Con `--completo` ejecuta además los experimentos complementarios, las comprobaciones de validez, el panel, el mapa y la exportación de resultados agregados, de modo que se reproducen todas las cifras de la memoria:

```bash
python src/ejecutar_todo.py --lista            # pasos disponibles
python src/ejecutar_todo.py                    # flujo principal
python src/ejecutar_todo.py --completo         # además, experimentos, validez y productos
python src/ejecutar_todo.py --desde ampliado   # reanudar desde un paso
```

La partición entrenamiento/prueba de referencia está versionada en `data/procesado/particion.csv`, de modo que los resultados son reproducibles. Guarda un hash del identificador de cada anuncio (no el identificador de Fotocasa) y el conjunto asignado; `cargar_particion()` comprueba que coincide exactamente con los datos y falla si no, en lugar de descartar anuncios en silencio. `python src/preprocesado.py` solo genera una partición nueva si se le pasa `--regenerar-particion`.

## Código de referencia

La primera implementación del proceso de adquisición de datos se basó en el repositorio público de Rocío Benítez:

[rociobenitez/fotocasa-scraper](https://github.com/rociobenitez/fotocasa-scraper)

Dicho proyecto proporcionó una base inicial para trabajar con Selenium y BeautifulSoup sobre contenido de Fotocasa, incluyendo navegación automatizada, scroll y extracción de atributos básicos de los anuncios.

A partir de esa referencia, el código de este repositorio se ha ampliado y reorganizado para adaptarlo a las necesidades específicas del TFM. Entre las principales ampliaciones se encuentran:

- cobertura de las ocho provincias andaluzas;
- descubrimiento y procesamiento de municipios y zonas;
- subdivisión recursiva de búsquedas grandes;
- gestión de checkpoints y reanudación;
- deduplicación acumulativa;
- reinicio y recuperación ante fallos del navegador;
- separación entre scraping de listados y scraping de detalle;
- validación de identidad de las fichas individuales;
- detección de anuncios retirados;
- extracción de variables adicionales;
- generación de métricas de cobertura y completitud;
- preparación de un conjunto de datos final orientado al análisis estadístico y al aprendizaje automático.

Por tanto, este repositorio no constituye una copia directa del proyecto de referencia, sino una adaptación y extensión desarrollada específicamente para los objetivos metodológicos de este TFM.

## Estructura del repositorio

```text
tfm-vivienda-andalucia/
├── scrapers/                         Adquisición de datos de Fotocasa
│   ├── fotocasa_base.py              lógica común del scraper de listados
│   ├── provincias.py                 provincias y URL de partida
│   ├── scraper_fotocasa_<provincia>.py   un lanzador por provincia
│   ├── scraper_fotocasa_andalucia.py     lanza las ocho provincias
│   ├── scraper_detalle_fotocasa.py   fichas de detalle y validación
│   └── scraper_capitales.py          capitales: listado + detalle a la vez
│
├── src/                              Preparación del conjunto de datos
│   ├── procesar_mivau.py
│   ├── combinar_fotocasa.py
│   ├── enriquecer_fotocasa.py
│   ├── limpieza.py
│   ├── preprocesado.py               variables y partición entrenamiento/prueba
│   ├── variables_extra.py            variables de texto, geografía y renta
│   ├── modelado.py                   ajuste (Optuna) y evaluación de modelos
│   ├── ablacion_variables.py         aportación de cada grupo de variables
│   ├── embeddings_texto.py           representación del texto con un modelo de lenguaje
│   ├── redes_neuronales.py           MLP y corrección por texto
│   ├── experimento_vecinos.py        experimento descartado: precio de las viviendas cercanas
│   ├── experimento_tramos.py         experimento descartado: modelos por tramo de precio
│   ├── experimento_texto.py          experimento: modelos de lenguaje más grandes para el texto
│   ├── experimento_duan.py           experimento: corrección de Duan al volver a euros
│   ├── experimento_clusters.py       experimento descartado: clústeres de viviendas como variable
│   ├── experimento_validez.py        validez: fuga por los importes del texto y validación espacial
│   ├── auditoria.py                  validez: referencia por €/m², errores, intervalos, sesgo de selección, casi duplicados
│   ├── modelo_final.py               modelo final e intervalos de predicción
│   ├── predecir.py                   predicción de nuevas viviendas con el modelo final
│   ├── mapa_predicciones.py          mapa interactivo de precio real frente a predicho
│   ├── dashboard.py                  panel web con los resultados clave
│   ├── exportar_resultados.py        copia los resultados agregados a resultados/
│   └── ejecutar_todo.py              ejecución del flujo (principal o --completo)
│
├── docs/
│   ├── index.html                    panel de resultados (GitHub Pages)
│   ├── mapa.html                     mapa público anonimizado
│   └── fuentes/                      tipografía Barlow del panel (SIL OFL)
│
├── ejemplos/
│   └── viviendas.json                viviendas de ejemplo para predecir.py
│
├── data/                             (contenido excluido del repositorio)
│   ├── provincias/                   listados provinciales
│   ├── capitales/                    extracción de capitales
│   ├── externos/
│   │   ├── mivau/                    Excel descargados del MIVAU
│   │   ├── ine/                      Excel descargados del INE (renta/: ADRH)
│   │   └── geo/                      línea de costa (sí se versiona)
│   └── procesado/                    salidas de src/ (particion.csv sí se versiona)
│
├── notebooks/
│   ├── 01_analisis_exploratorio.ipynb
│   ├── 02_modelado.ipynb
│   ├── 03_mejora_variables.ipynb
│   └── 04_interpretabilidad_y_robustez.ipynb
│
├── doc/
│   ├── figuras/                      generadas por los notebooks (única copia)
│   │   ├── eda/                      figuras del análisis exploratorio
│   │   ├── modelado/                 figuras de resultados y explicabilidad
│   │   ├── mejora/                   figuras del modelo ampliado
│   │   └── robustez/                 explicaciones locales, territorio, intervalos
│   └── memoria/                      memoria del TFM (LaTeX, plantilla TFUOC)
│       ├── TFM_Mario_Aroca.tex       documento principal (lee las figuras de doc/figuras/)
│       ├── bibliografia.bib
│       ├── diagrama_bloques.tex      diagrama TikZ del flujo de trabajo
│       ├── TFUOC.cls                 clase de la UOC
│       └── logos/, licenc/           imágenes que usa la plantilla
├── models/                           modelos entrenados (excluidos del repositorio)
├── .gitignore
├── requirements.txt
└── README.md
```

La carpeta `scrapers` contiene el código de adquisición de datos y `src` el de integración. Las fases posteriores del TFM (limpieza, análisis exploratorio, generación de variables y modelado) se incorporarán progresivamente en `src` y `notebooks`.

## Datos no incluidos en el repositorio

Los ficheros CSV obtenidos mediante scraping de Fotocasa **no se publican en este repositorio**.

El objetivo del repositorio es hacer reproducible el código y documentar la metodología, no redistribuir el contenido obtenido del portal inmobiliario. Por esta razón, los datos extraídos, checkpoints, ficheros de estado y otros resultados de las ejecuciones se encuentran excluidos mediante `.gitignore`.

Esta decisión permite separar claramente:

- el código desarrollado para el TFM;
- las fuentes públicas que pueden descargarse de sus organismos oficiales;
- los datos obtenidos mediante scraping, que se mantienen fuera del repositorio público.

## Requisitos

Se recomienda utilizar Python 3.10 o superior.

Las principales dependencias son `selenium`, `beautifulsoup4` y `pandas` para la adquisición, y `xlrd` y `openpyxl` para leer los Excel de las fuentes oficiales.

La instalación completa puede realizarse mediante:

```bash
pip install -r requirements.txt
```

También es necesario disponer de Google Chrome. Las versiones recientes de Selenium pueden gestionar automáticamente el controlador compatible mediante Selenium Manager.

## Ejecución

### Ejecutar una provincia

Desde la carpeta `scrapers`:

```bash
python scraper_fotocasa_malaga.py
```

El mismo esquema puede utilizarse para las demás provincias.

### Ejecutar todas las provincias

```bash
python scraper_fotocasa_andalucia.py
```

### Ejecutar el enriquecimiento de detalle

Una vez generados los ficheros provinciales:

```bash
python scraper_detalle_fotocasa.py
```

El scraper de detalle combina los anuncios provinciales, elimina duplicados y visita las fichas individuales para completar el conjunto de datos.

### Ejecutar la extracción de capitales

```bash
python scraper_capitales.py                   # las ocho capitales
python scraper_capitales.py malaga sevilla    # solo las indicadas
```

Las capitales que ya alcanzan el objetivo de anuncios validados (`OBJETIVO_VALIDOS`) se omiten. La ejecución puede interrumpirse y relanzarse: continúa por la zona en la que se quedó.

### Preparar el conjunto de datos

Tras colocar los Excel del MIVAU en `data/externos/mivau/` y los del INE en `data/externos/ine/`, desde la raíz del repositorio:

```bash
python src/procesar_mivau.py
python src/combinar_fotocasa.py
python src/enriquecer_fotocasa.py
python src/limpieza.py
```

El resultado es `data/procesado/fotocasa_andalucia_limpio.csv`. Para ejecutar después todo el modelado, ver «Ejecución completa» en la sección de modelado, o directamente `python src/ejecutar_todo.py --desde modelado`.

## Metodología

El flujo completo, desde los datos descargados hasta el modelo final, se ejecuta con `src/ejecutar_todo.py` y sigue estas etapas:

1. Integración de Fotocasa con MIVAU e INE por código de municipio (`enriquecer_fotocasa.py`).
2. Limpieza con 11 reglas documentadas y umbrales centralizados (`limpieza.py`).
3. Análisis exploratorio (notebook 01).
4. Preprocesado común a todos los modelos y partición 80/20 estratificada por provincia, versionada en `data/procesado/particion.csv` (`preprocesado.py`).
5. Comparación de regresión lineal, Random Forest, XGBoost, LightGBM y CatBoost, con hiperparámetros ajustados con Optuna (TPE, 40 pruebas) y validación cruzada en 5 particiones (`modelado.py`, notebook 02).
6. Ampliación con variables de texto, geografía y renta, estudio de ablación, MLP y corrección por texto con un modelo de lenguaje (`variables_extra.py`, `ablacion_variables.py`, `embeddings_texto.py`, `redes_neuronales.py`, notebook 03).
7. Modelo final con intervalos de predicción conformales, interpretabilidad con SHAP, análisis territorial y robustez con *bootstrap* (`modelo_final.py`, notebook 04).

Todas las decisiones (hiperparámetros, elección de modelo, incorporación de variables) se toman con validación cruzada sobre el conjunto de entrenamiento, y el conjunto de prueba se usa para medir el error de los modelos ya decididos. Como se consultó en varias etapas (modelo inicial, ampliado y final), no puede descartarse por completo un ligero sobreajuste adaptativo; la similitud entre validación cruzada y prueba aporta evidencia de estabilidad. Los mismos pliegues sirven para ajustar los hiperparámetros con Optuna y para comparar modelos, por lo que las métricas de validación cruzada son sobre todo un criterio de selección (una estimación independiente requeriría validación cruzada anidada).

## Métricas de evaluación

Todas las métricas se calculan en la escala original del precio (euros), tras revertir la transformación logarítmica con la que se entrenan los modelos:

- Mean Absolute Error (MAE);
- Root Mean Squared Error (RMSE);
- coeficiente de determinación (R²);
- error porcentual absoluto medio y mediano (MAPE y MdAPE), que pesan igual a todas las viviendas con independencia de su precio.

La predicción en euros se obtiene como la exponencial de la predicción en logaritmo, que estima la mediana del precio condicionada a las variables.

El criterio de ajuste y de selección es el RMSE del logaritmo del precio en validación cruzada. Las diferencias entre modelos en el conjunto de prueba se contrastan con *bootstrap* pareado (2.000 remuestreos), y la incertidumbre de cada predicción se expresa con intervalos conformales del 80 % y el 90 %.

## Reproducibilidad

- **Semillas fijas** en la partición, los pliegues de validación cruzada, Optuna y el entrenamiento de los modelos.
- **Partición versionada:** `data/procesado/particion.csv` forma parte del repositorio y todos los experimentos la leen en lugar de volver a dividir los datos. Solo se regenera con `python src/preprocesado.py --regenerar-particion`.
- **Parámetros en ficheros:** umbrales de limpieza (`UMBRALES` en `limpieza.py`), espacios de búsqueda y hiperparámetros elegidos (`espacios_busqueda.csv`, `hiperparametros.json`) y cuantiles de los intervalos (`cuantiles_conformales.json` y `cuantiles_tabular.json`). Las tablas agregadas se publican en `resultados/` (`python src/exportar_resultados.py`), sin información de viviendas individuales. Las cifras de las tablas de la memoria proceden de ellos.
- **Versiones exactas** de todas las dependencias en `requirements.txt` (Python 3.11.5). Es necesario: con otras versiones o en otro sistema, XGBoost produce modelos ligeramente distintos con la misma semilla; LightGBM, el modelo final, da resultados idénticos.
- **Figuras trazables:** los notebooks no entrenan modelos; leen los resultados guardados por los scripts y generan todas las figuras de `doc/figuras/`.

Lo único que no se puede reproducir de forma exacta es la extracción, porque el contenido de Fotocasa cambia cada día y los anuncios extraídos no se publican. Con unos datos de la misma estructura (y una partición nueva), `python src/ejecutar_todo.py` repite todo el análisis.

## Consideraciones y limitaciones

El proyecto presenta varias limitaciones que deben tenerse en cuenta al interpretar los resultados:

- Los precios publicados en Fotocasa son precios de oferta y no precios finales de compraventa.
- La oferta observada en un portal inmobiliario no representa necesariamente la totalidad del mercado residencial.
- Algunos anuncios pueden desaparecer entre la extracción del listado y la consulta de detalle.
- Determinadas características de los inmuebles pueden estar ausentes o ser declaradas de forma no homogénea por los anunciantes.
- Las coordenadas proporcionadas por los portales inmobiliarios pueden ser aproximadas y no deben interpretarse necesariamente como la dirección exacta del inmueble.
- Las fuentes externas pueden presentar diferentes frecuencias temporales y niveles de agregación territorial.
- El número de anuncios observados puede verse condicionado por la forma en que el portal carga y presenta sus resultados.

A ellas se suman las que se derivan de los resultados: el modelo predice precios de **oferta**, no de cierre; mantiene una regresión hacia la media en los extremos de precio (sobrestima el quintil más barato en torno a un 13 % e infravalora el más caro en torno a un 11 %), y los intervalos de predicción cubren menos de lo nominal en esos extremos. Se discuten en detalle en la memoria.

## Uso responsable

El código de scraping se ha desarrollado exclusivamente con fines académicos y de investigación dentro del contexto del TFM.

No se incluyen mecanismos destinados a superar CAPTCHAs, controles de acceso o medidas explícitas de bloqueo. Si el portal limita o impide una determinada consulta, el proceso debe registrar la incidencia y detener o continuar la ejecución de forma controlada.

La publicación de este repositorio tiene como finalidad documentar la metodología y compartir el código desarrollado, no redistribuir el contenido obtenido del portal.

## Autor

Mario Aroca Páez

Trabajo Fin de Máster  
Máster Universitario en Ciencia de Datos  
Universitat Oberta de Catalunya (UOC)

## Referencias técnicas

- [Repositorio de referencia: rociobenitez/fotocasa-scraper](https://github.com/rociobenitez/fotocasa-scraper)
- [Selenium](https://www.selenium.dev/documentation/)
- [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)
- [pandas](https://pandas.pydata.org/docs/)
- [scikit-learn](https://scikit-learn.org/stable/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [LightGBM](https://lightgbm.readthedocs.io/)
- [Optuna](https://optuna.org/)
- [SHAP](https://shap.readthedocs.io/)

## Estado del proyecto

Proyecto en desarrollo.

- [x] Extracción de listados y fichas de detalle de las ocho provincias.
- [x] Integración con MIVAU e INE mediante código de municipio.
- [x] Ampliación de la muestra de las capitales de provincia.
- [x] Limpieza del conjunto de datos.
- [x] Análisis exploratorio.
- [x] Entrenamiento, evaluación e interpretación de modelos.
- [x] Variables adicionales (texto, geografía, renta) y ablación.
- [x] Redes neuronales: MLP y corrección por texto con un modelo de lenguaje.
- [x] Explicaciones locales, análisis territorial, robustez estadística e intervalos de predicción.
- [ ] Memoria (capítulos de métodos y resultados redactados; en revisión).
- [ ] Demo interactiva del modelo.
