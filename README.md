# VisionTech Solutions — Evaluación 4

Sistema de clasificación de imágenes mediante Deep Learning, desarrollado para la Evaluación 4 de Ingeniería en Informática de INACAP.

**Integrantes:** Ignacio Garrido y Gonzalo Sandoval.

[![Integración continua](https://github.com/IgnacioG21/Machine-Leaning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/IgnacioG21/Machine-Leaning/actions/workflows/ci.yml)

## 1. Descripción del proyecto

VisionTech Solutions utiliza redes neuronales convolucionales (CNN) entrenadas con CIFAR-10. La solución permite cargar una imagen, preprocesarla y clasificarla con el modelo inicial, el modelo mejorado o su versión optimizada. También permite comparar los tres modelos sobre una misma imagen.

El conjunto de datos contiene 60.000 imágenes RGB de 32 × 32 píxeles, distribuidas en diez categorías: avión, automóvil, pájaro, gato, ciervo, perro, rana, caballo, barco y camión. Se utilizaron 40.000 imágenes para entrenamiento, 10.000 para validación y 10.000 para prueba, con una partición estratificada y semilla 42.

## 2. Resultados experimentales

| Modelo | Accuracy de validación |
|---|---:|
| Inicial | 28,35 % |
| Experimento 1 — Mejora del entrenamiento | 55,90 % |
| Experimento 2 — Mejora de arquitectura | 76,98 % |
| Experimento 3 — Regularización y aprendizaje adaptativo | 86,53 % |

El experimento 3 fue seleccionado como modelo mejorado. Se aplicó cuantización post-entrenamiento Float16 mediante TensorFlow Lite para obtener el modelo optimizado, seleccionado a partir de los resultados de validación antes de evaluar el conjunto de prueba.

### Comparación final (10.000 imágenes de prueba)

| Indicador | Inicial | Mejorado | Optimizado |
|---|---:|---:|---:|
| Accuracy | 28,93 % | 85,43 % | 85,40 % |
| Precision macro | 29,39 % | 85,53 % | 85,51 % |
| Recall macro | 28,93 % | 85,43 % | 85,40 % |
| F1-score macro | 26,04 % | 85,28 % | 85,25 % |
| Tamaño (MiB) | 0,137 | 3,605 | 0,591 |
| Latencia media (ms) | 7,11 | 23,90 | 2,07 |
| Latencia P95 (ms) | 8,77 | 28,92 | 2,79 |
| Predicciones por segundo (estimadas) | 140,56 | 41,84 | 483,15 |

Se recomienda utilizar el modelo optimizado: reduce el tamaño del archivo un 83,60 % y la latencia media un 91,34 % respecto al modelo mejorado, con una disminución de solo 0,03 puntos porcentuales de accuracy en prueba. Las latencias corresponden al protocolo de evaluación en CPU del notebook y pueden variar según el equipo. El tamaño del archivo no equivale al consumo de RAM.

Fuentes de resultados: [`metricas_experimentos.csv`](resultados/metricas_experimentos.csv) y [`comparacion_modelos.csv`](resultados/comparacion_modelos.csv).

## 3. Tecnologías y requisitos

- Python 3.13.
- TensorFlow 2.21.0, Keras 3.15.1 y TensorFlow Lite.
- NumPy, pandas y Pillow.
- Streamlit para la interfaz de usuario.
- pytest y GitHub Actions para pruebas e integración continua.
- Dependencias de ejecución en `requirements.txt`; dependencias del notebook en `requirements_notebook.txt`.

La aplicación funciona localmente mediante CPU. No necesita GPU ni reentrenamiento para realizar predicciones.

## 4. Instalación y ejecución local

Clonar el repositorio:

```bash
git clone https://github.com/IgnacioG21/Machine-Leaning.git
cd Machine-Leaning
python -m venv .venv
```

Activar el entorno virtual según el sistema:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Instalar las dependencias y comprobar su consistencia:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Ejecutar la aplicación desde la raíz del repositorio:

```bash
python -m streamlit run app.py
```

Abrir [http://localhost:8501](http://localhost:8501). Para detener el servidor, utilizar `Ctrl+C` en la terminal.

## 5. Uso de la aplicación

1. Cargar una imagen JPG, JPEG o PNG.
2. Revisar la imagen original y su versión preprocesada a 32 × 32 píxeles RGB, normalizada entre 0 y 1.
3. Seleccionar un modelo individual o el modo de comparación de los tres modelos.
4. Presionar **Clasificar imagen**.
5. Revisar la categoría predicha, confianza, latencia, tabla y gráficos comparativos cuando corresponda.
6. Descargar los resultados en CSV, si se requiere conservar evidencia.

La confianza es una puntuación del modelo, no una garantía de acierto. El clasificador siempre asigna una de las diez categorías de CIFAR-10 y puede cometer errores, especialmente con fotografías ajenas a la distribución de entrenamiento. No dispone de una categoría de rechazo para objetos desconocidos.

## 6. Arquitectura y modelos

```text
Usuario → Streamlit (app.py) → Preprocesamiento RGB 32 × 32
        → Motor de inferencia (inferencia.py)
        → Modelo Keras o TensorFlow Lite → Resultados y CSV
```

| Archivo | Función |
|---|---|
| `modelo_inicial.keras` | Modelo original proporcionado por el docente. |
| `modelo_experimento_1.keras` | Primera estrategia experimental. |
| `modelo_experimento_2.keras` | CNN con arquitectura mejorada. |
| `modelo_experimento_3.keras` | Modelo definitivo entrenado. |
| `modelo_mejorado.keras` | Copia del experimento 3 seleccionado. |
| `modelo_optimizado.tflite` | Modelo optimizado Float16. |

Todos los modelos se encuentran en `modelos/`. Deben conservarse junto al código. El motor de inferencia genera temporalmente una copia compatible del modelo inicial cuando se requiere, sin modificar el archivo original.

## 7. Pruebas automatizadas e integración continua

Para ejecutar las pruebas localmente:

```bash
python -m pytest -v tests
```

Las pruebas verifican el preprocesamiento RGB, el rechazo de entradas inválidas, la carga de los tres modelos finales, las dimensiones de salida, las predicciones y las categorías válidas.

El workflow [`ci.yml`](.github/workflows/ci.yml) está configurado para ejecutarse ante eventos `push` y `pull_request` en GitHub Actions. Utiliza Ubuntu, Python 3.13, instala las dependencias y ejecuta pytest en CPU.

**Evidencia de CI:** [ejecución #1 aprobada](https://github.com/IgnacioG21/Machine-Leaning/actions/runs/48120111891), commit `be80db4`, disparada mediante push a `main`. Resultado: 10 pruebas aprobadas, una advertencia no bloqueante de pytest y duración total de 1 minuto y 6 segundos. La configuración contempla pull requests; esta evidencia corresponde específicamente a un push.

## 8. Reproducción de los experimentos

Abrir [`Evaluacion_4_DeepLearning.ipynb`](notebooks/Evaluacion_4_DeepLearning.ipynb) en Google Colab con GPU habilitada para el entrenamiento, ejecutar las celdas en orden y proporcionar `modelos/modelo_inicial.keras` cuando se solicite. El notebook incluye preparación de datos, diagnóstico, tres experimentos, optimización y comparación final.

El modo alternativo de recuperación utiliza el respaldo histórico correspondiente, verifica los pesos y recalcula las métricas. No es necesario para ejecutar la aplicación local. La semilla y las configuraciones están documentadas; no se garantiza identidad numérica entre nuevos entrenamientos realizados en diferentes entornos.

## 9. Estructura del repositorio

```text
Machine-Leaning/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── evidencias/                  # Pruebas, capturas y CSV de la aplicación
├── modelos/                     # Modelos inicial, experimentales y finales
├── notebooks/
│   └── Evaluacion_4_DeepLearning.ipynb
├── resultados/                  # Métricas, historiales y gráficos
├── tests/test_modelo.py
├── app.py                       # Interfaz Streamlit
├── inferencia.py                # Motor de inferencia reutilizable
├── requirements.txt
├── requirements_notebook.txt
├── .gitignore
└── README.md
```

## 10. Repositorio y documentación

- Repositorio: [IgnacioG21/Machine-Leaning](https://github.com/IgnacioG21/Machine-Leaning).
- Integración continua: [GitHub Actions](https://github.com/IgnacioG21/Machine-Leaning/actions).
- Resultados experimentales: [`resultados/`](resultados/).
- Evidencias de funcionamiento y pruebas: [`evidencias/`](evidencias/).

Proyecto académico — Evaluación 4 de Deep Learning, Ingeniería en Informática, INACAP.
