# Priorización de clientes para campañas de depósitos a plazo

Proyecto integrador del curso **Data Mining Tools (CC209) – UPC, 2026**. Estado actual: **TF1 (semana 15)**.

## Problema

Un banco portugués vende depósitos a plazo por teléfono y solo el 11.7 % de las llamadas termina en suscripción. La pregunta del proyecto es:

> Con la información disponible **antes de llamar**, ¿se puede ordenar a los clientes de modo que llamando solo al 20 % con mayor puntaje se alcance a la mayoría de los que suscribirían?

- **Tipo de problema:** clasificación binaria con clase minoritaria, usada como ranking.
- **Unidad de análisis:** un contacto de campaña.
- **Criterios de utilidad:** captar al menos el 50 % de los suscriptores llamando al 20 % de los clientes, superar a una regla de negocio simple y no usar información posterior a la llamada.

## Datos

| | |
|---|---|
| Dataset | [Bank Marketing – UCI ML Repository, id 222](https://archive.ics.uci.edu/dataset/222/bank+marketing) (versión `bank-full`) |
| Autores | S. Moro, P. Rita, P. Cortez (2014). DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306) |
| Licencia | CC BY 4.0 |
| Tamaño | 45 211 contactos, 16 variables de entrada, objetivo `y` (11.7 % "yes") |
| Periodo | Mayo 2008 – noviembre 2010, ordenado por fecha (sin año explícito) |

`data/raw/bank_marketing.csv` es la copia sin modificar que entrega `ucimlrepo`. Si se borra, `python -m src.data` la descarga de nuevo.

La variable `duration` se **excluye** del modelo: se conoce solo cuando la llamada terminó, es decir, cuando ya se sabe el resultado (data leakage).

## Resultados del TF1

**El modelo elegido (Random Forest sin `month` ni `day`) no demostró ser mejor que la regla de negocio en un periodo posterior.** La prueba final usa 1,814 contactos de test posteriores a los de entrenamiento. Se evaluó una sola vez, con el modelo y el protocolo ya fijados en el commit `366fa87`.

| Captura en el top 20 % | Total | Resto de mayo 2009 | Jun. 2009 – nov. 2010 |
|---|---|---|---|
| **Random Forest (elegido)** | **34.7 %** | 35.0 % | 25.1 % |
| Regresión logística (comparación) | 38.6 % | 33.8 % | 32.4 % |
| HistGradientBoosting (configuración del TP1) | 34.2 % | 33.8 % | 24.0 % |
| Regla de negocio | 35.8 % | 18.8 % | 32.4 % |
| *Tasa de suscripción* | *32.7 %* | *11.6 %* | *45.6 %* |

- **Random Forest frente a la regla:** -1.0 punto en total (IC 95 %: -4.3 a +1.9). Gana en el resto de mayo (+16.2) y pierde desde junio (-7.2).
- **Límite de la métrica:** con una tasa de 32.7 %, incluso un modelo perfecto captaría solo alrededor del 61 %. Por eso también reportamos la captura normalizada.
- **Logística:** tuvo mejor resultado (+2.9 puntos frente a la regla; IC 95 %: +1.3 a +4.9), pero no reemplazó al modelo elegido. Cambiarlo después de ver la prueba invalidaría la evaluación.
- **Mismo periodo:** con todo test (split aleatorio), Random Forest capta 53.1 %, la regla 39.0 % y el modelo del TP1, 62.3 %. Estas cifras no estiman el rendimiento en una campaña futura.

## Evolución del TP1 al TF1

| Elemento | TP1 | TF1 | Motivo del cambio |
|---|---|---|---|
| Preparación | Un solo preprocesamiento | 4 variantes en el mismo `Pipeline`; para quitar `contact = unknown` se imputa la moda de train | Comprobar si los marcadores de periodo perjudican; borrar solo la columna no elimina la señal |
| Variables | Con `month` y `day` | Sin `month` ni `day` | En los tres modelos, quitarlas mejoró la validación temporal |
| Validación | Split aleatorio y `StratifiedKFold`; prueba temporal como control | 3 ventanas temporales crecientes; prueba final posterior | El split aleatorio daba una expectativa demasiado optimista. `TimeSeriesSplit` no servía: no hay historial antes de la fila 24060 |
| Modelo(s) | 3 modelos sin ajustar; HistGradientBoosting preliminar | 480 pruebas (3 modelos × 4 variantes × 40); Random Forest elegido con una regla fijada de antemano | Comparar con el mismo presupuesto y sin usar test |
| Métricas | PR-AUC, ROC-AUC, captura y lift | También captura normalizada, precisión en el top 20 % e intervalos bootstrap pareados | La captura máxima depende de la tasa; sin intervalos no se sabe si una diferencia es estable |
| Empates | Se resolvían por orden de fila | Valor esperado de un desempate al azar | El método anterior perjudicaba a la regla en la prueba temporal del TP1: **32.4 % pasa a 35.8 %** (en validación, 37.3 % pasa a 37.8 %) |
| Decisión | Umbral fijo | 20 % superior de cada lista | El umbral del 20 % de febrero-abril llamaría al 27 % en mayo |
| Calibración | Pendiente | Evaluada y descartada | Platt e isotónica empeoraron el Brier (0.074 → 0.084 y 0.088) |
| Segmentos y errores | Pendiente | K-Means, PCA, SHAP, permutación y análisis de errores | Encontrar dónde y por qué puede fallar el modelo |

Con la corrección de empates, en la prueba temporal del TP1 HistGradientBoosting (34.0 %) y Random Forest (31.8 %) captan menos que la regla. Los notebooks 01 y 02 y sus archivos conservan los resultados originales del TP1.

## Dónde falla el modelo

Resultados de las ventanas de validación (notebooks 04 y 05):

- **Saldos bajos o negativos (grupo A):** encuentra solo al 6.8 % de los suscriptores, frente a 43.5 % y 40.6 % en los otros grupos.
- **Entre 30 y 59 años:** encuentra a cerca del 22-23 %. En este rango está el 88 % de los suscriptores omitidos.
- **Rechazo anterior (`failure`):** encuentra solo al 5 % de los suscriptores.
- **Clientes mayores:** la edad pesa mucho, pero antes de febrero de 2009 solo había 26 clientes de 61 años o más para entrenar. Las cinco llamadas sin venta con mayor puntaje son de jubilados de 68 a 72 años.

Las explicaciones SHAP describen el modelo, no demuestran causas.

## Arquitectura

```mermaid
flowchart LR
    A[Datos UCI] --> B[Limpieza y separación temporal<br/>src/data.py]
    B --> C[Optuna + MLflow<br/>src/experiments.py]
    C --> D[Configuración fijada<br/>tf1_config_seleccionada.json]
    D --> E[Entrenamiento y prueba final<br/>src/final.py]
    E --> F[modelo_final.joblib<br/>preprocesamiento + modelo]
    U[Usuario: formulario o CSV] --> G[App de Streamlit]
    F --> G
    G --> H[Puntaje, 20 % superior<br/>y explicación SHAP]
```

## Estructura

```
TP/
├── streamlit_app.py                 aplicación (punto de entrada de Streamlit Cloud)
├── .streamlit/config.toml           tema y opciones de la app
├── data/raw/bank_marketing.csv      datos originales
├── notebooks/
│   ├── 01_eda.ipynb                 TP1: problema, dataset, EDA y calidad
│   ├── 02_preparacion_y_modelos.ipynb  TP1: modelos preliminares y plan
│   ├── 03_experimentacion.ipynb     TF1: búsqueda, selección, calibración y umbral
│   ├── 04_segmentacion.ipynb        TF1: K-Means, PCA y errores por grupo
│   ├── 05_interpretacion_errores.ipynb  TF1: SHAP, permutación y análisis de errores
│   └── 06_evaluacion_final.ipynb    TF1: prueba final, conclusiones y riesgos
├── src/
│   ├── config.py                    rutas, semilla, columnas y cortes temporales
│   ├── data.py                      descarga, limpieza y separación de datos
│   ├── features.py                  preprocesamiento y variantes
│   ├── evaluate.py                  métricas, regla de negocio y bootstrap
│   ├── experiments.py               búsqueda con Optuna, registro en MLflow y selección
│   ├── segments.py                  segmentación de clientes
│   ├── explain.py                   contribuciones SHAP (notebooks y app)
│   └── final.py                     entrenamiento y evaluación final
├── models/
│   ├── modelo_final.joblib          pipeline del TF1 (lo carga la app)
│   └── modelo_preliminar.joblib     modelo del TP1
├── reports/
│   ├── figures/                     gráficos (01-12: TP1; 13-23: TF1)
│   ├── metricas_*.csv               resultados originales del TP1
│   ├── tf1_experimentos.csv         las 480 pruebas, con parámetros, métricas e ID de MLflow
│   ├── tf1_config_seleccionada.json configuración fijada antes de la prueba final
│   ├── tf1_prueba_final*.csv        métricas y puntajes de la prueba final
│   ├── tf1_test_completo.csv        evaluación complementaria
│   └── *TP1*                        informe y presentación del TP1
├── requirements.txt                 dependencias de la app
├── requirements-dev.txt             + notebooks, Optuna y MLflow
└── README.md
```

## Cómo ejecutar

Requiere Python 3.11 o superior (desarrollado con 3.13).

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

(en macOS / Linux: `source .venv/bin/activate`)

```bash
pip install -r requirements-dev.txt
```

### Reproducir el TF1

Todos los comandos se ejecutan desde la raíz del proyecto, con el entorno activado.

1. **Opcional:** repetir las 480 pruebas (unos 11 minutos en un equipo de 24 hilos). Reemplaza `reports/tf1_experimentos.csv` y crea ejecuciones de MLflow con ID nuevos:

```bash
python -m src.experiments
```

2. Ejecutar los notebooks de selección y análisis:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/03_experimentacion.ipynb notebooks/04_segmentacion.ipynb notebooks/05_interpretacion_errores.ipynb
```

3. Entrenar el modelo final y reproducir la prueba. **No debe usarse para volver a elegir un modelo:**

```bash
python -m src.final
```

4. Ejecutar el notebook de resultados finales:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/06_evaluacion_final.ipynb
```

La semilla es `SEED = 42`. Puede haber diferencias mínimas de redondeo entre equipos. **No hace falta volver a ejecutar el notebook 02:** usaría las métricas corregidas y reemplazaría los resultados originales del TP1.

La base `mlflow.db` es local y no se sube a GitHub. El CSV incluye los parámetros, las métricas y el ID de cada prueba. Después de repetir la búsqueda, se puede abrir MLflow con:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Aplicación

```bash
python -m streamlit run streamlit_app.py
```

Se abre en http://localhost:8501. Tiene tres pestañas:

- **Evaluar un cliente:** muestra el puntaje, la posición de referencia y las variables que más influyeron (SHAP).
- **Priorizar una lista (CSV):** ordena los clientes, recomienda llamar al **20 % superior de la lista** y permite descargar el resultado. Incluye 200 clientes de ejemplo que no se usaron para entrenar.
- **Sobre el modelo:** resultados de la prueba final y limitaciones.

La app usa exactamente el modelo evaluado, sin reentrenarlo. Es una **demostración académica y no debe usarse para decidir llamadas reales**.

Uso del modelo desde Python:

```python
import joblib
import numpy as np

art = joblib.load("models/modelo_final.joblib")
puntajes = art["pipeline"].predict_proba(X_nuevo[art["columnas_entrada"]])[:, 1]
n_llamar = int(np.ceil(len(puntajes) * art["capacidad"]))
a_llamar = np.argsort(-puntajes, kind="stable")[:n_llamar]   # posiciones de los clientes a llamar
```

## Despliegue en Streamlit Community Cloud

El repositorio ya está preparado; no hace falta cambiar código. Si la app ya está conectada a este repositorio, se actualiza después de cada push.

1. Subir el proyecto a un repositorio de GitHub (puede ser público o privado). Deben subirse `models/modelo_final.joblib`, `reports/tf1_prueba_final.csv` y `data/raw/bank_marketing.csv`: la app los necesita y no están en `.gitignore`.
2. En https://share.streamlit.io → **Create app** → elegir el repositorio y la rama.
3. **Main file path:** `streamlit_app.py`.
4. En **Advanced settings → Python version** elegir **3.13** (pandas 3 no funciona con versiones anteriores a 3.11).
5. Deploy. Streamlit instala `requirements.txt` automáticamente; no se necesitan secretos.

Si se vuelve a entrenar el modelo con otra versión de scikit-learn, hay que actualizar la versión en `requirements.txt`: el `.joblib` solo se carga de forma confiable con la misma versión con la que se guardó.

**Plan de contingencia para la exposición:** si falla la conexión, ejecutar la app localmente con el comando de la sección anterior; no depende de ningún servicio externo.

## Matriz de decisiones de herramientas

| Necesidad | Herramienta elegida | Alternativa considerada | Justificación |
|---|---|---|---|
| Obtención de datos | `ucimlrepo` + copia en `data/raw` | Descarga manual del zip | Usa la fuente oficial; la copia local evita depender de que UCI esté en línea |
| EDA | pandas + matplotlib/seaborn | ydata-profiling | Permite elegir gráficos según cada pregunta, en lugar de generar un reporte automático |
| Preparación | `Pipeline` + `ColumnTransformer` | Transformar el DataFrame a mano | Se ajusta solo con train y se guarda con el modelo, así que la app aplica las mismas transformaciones |
| Validación | Ventanas temporales propias | `TimeSeriesSplit`, split aleatorio | Las ventanas iguales entrenaban sin historial; el split aleatorio mezcla periodos |
| Baseline | `DummyClassifier` + regla de negocio | Solo Dummy | La regla es una alternativa simple y realista; resultó difícil de superar |
| Modelamiento | Logística, Random Forest e HistGradientBoosting | XGBoost / LightGBM | Comparan un modelo lineal con dos tipos de modelos de árboles sin agregar otra librería |
| Métricas | PR-AUC, ROC-AUC, captura (también normalizada) y precisión en el top 20 %; bootstrap pareado | Accuracy | Se ajustan a un ranking con clases desbalanceadas y permiten comparar periodos con tasas distintas |
| Optimización | Optuna (TPE) | `GridSearchCV`, búsqueda aleatoria | Explora rangos continuos con un presupuesto fijo e igual para cada combinación |
| Registro de experimentos | MLflow (SQLite local) + CSV | Solo un CSV | MLflow permite comparar ejecuciones; el CSV permite consultarlas desde el repositorio |
| Técnica adicional | K-Means (análisis) + PCA (visualización) | UMAP, DBSCAN | Los grupos son fáciles de describir y aplicar a clientes nuevos, y medimos su estabilidad; PCA muestra las cargas de cada variable |
| Interpretabilidad | SHAP + importancia por permutación | Solo importancia interna de Random Forest | SHAP explica puntajes globales e individuales; la permutación mide si la variable ayuda a ordenar |
| Persistencia | `joblib` | pickle / ONNX | Guarda el pipeline completo de scikit-learn; se fijan las versiones para poder cargarlo |
| Despliegue | Streamlit | FastAPI | Una interfaz es más útil que un endpoint para la demostración; Docker no era necesario |

## Conclusiones y limitaciones

**Qué puede concluirse**
- Se puede ordenar mejor que la regla **dentro del mismo periodo**, pero no demostramos esa ventaja con el modelo elegido en un periodo posterior.
- Validar con un split aleatorio daba una expectativa demasiado optimista.
- `month` y `day` empeoran la validación temporal.

**Qué no puede concluirse**
- Que una variable cause la suscripción o que el modelo funcione en otro banco, país o año.
- Que la logística sea mejor en general: habría que confirmarlo con datos nuevos.
- Por qué cambió la tasa desde junio de 2009 o cuántas llamadas conviene hacer: faltan datos de selección y costos.

**Limitaciones**
- **Datos:** un solo banco portugués (2008-2010), sin identificador de cliente, año explícito ni costos. Solo incluye clientes que el banco decidió contactar.
- **Validación y modelo:** solo hay tres ventanas y ninguna incluye el gran cambio de tasa. La ventaja de Random Forest en validación fue pequeña y dependió de febrero; el IC 95 % de su diferencia con la logística incluye el cero.
- **Prueba final:** no es totalmente ciega, porque el TP1 exploró ese periodo con el EDA y evaluó modelos con otras filas de las mismas fechas. Los intervalos tampoco incluyen la variación entre campañas.

**Riesgos fuera de este contexto:** rendir peor que la regla, dejar fuera a clientes con saldos bajos, causar un trato desigual por edad e interpretar el puntaje como una probabilidad.

**Trabajo futuro:** comparar la logística, Random Forest y la regla en una campaña nueva; reentrenar con datos recientes; vigilar los cambios de tasa y los resultados por grupo; conseguir costos reales; y hacer una prueba controlada.

## Uso de herramientas de IA generativa

Se usó un asistente de IA (Claude, de Anthropic) de manera significativa en el proyecto:

- **TP1:** estructura del repositorio, código de `src/` y de los notebooks, y borradores de las interpretaciones.
- **TF1:** propuesta del plan y de las decisiones metodológicas; código de la validación, los experimentos, el análisis y la app; ejecución de los experimentos y de la prueba final; y borradores de las interpretaciones, las conclusiones y este README.

El grupo es responsable de revisar, comprender y defender el análisis y las conclusiones.
