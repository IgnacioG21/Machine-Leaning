# VisionTech Solutions — Evaluación 4
Clasificación de imágenes CIFAR-10. Proyecto de Ignacio Garrido y Gonzalo Sandoval.

## Requisitos y ejecución técnica
Python 3.13. Instalar: `python -m pip install -r requirements.txt`.
Conservar los archivos de `modelos/` junto al código; el modelo inicial debe permanecer intacto. `inferencia.py` genera su copia compatible temporalmente.
Ejecutar pruebas: `python -m pytest -v tests`.
Para reproducir los experimentos en Colab: habilitar GPU, abrir el notebook y ejecutar todo con `modelo_inicial.keras`.
El modo alternativo de recuperación requiere el respaldo histórico original; los pesos se verifican y las métricas se recalculan. No se garantiza identidad numérica entre nuevos entrenamientos.

## Interfaz y CI
La interfaz Streamlit se implementará después de validar los resultados del notebook. Una vez incorporada `app.py`, iniciar con `streamlit run app.py`.
El workflow se encuentra en `.github/workflows/ci.yml`. Subir código, pruebas y los tres modelos finales a GitHub; comprobar ejecución ante push/pull request y guardar evidencia.
El enlace al repositorio y los aportes de ambos integrantes deben registrarse antes de entregar.

## Ejecución de VisionTech Solutions

VisionTech Solutions es una aplicación desarrollada mediante Streamlit para la clasificación de imágenes pertenecientes a las diez categorías de CIFAR-10.

### Requisitos

- Python 3.13.
- Dependencias especificadas en `requirements.txt`.
- Modelos entrenados disponibles en el directorio `modelos/`.

### Instalación

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

La instalación de dependencias debe realizarse con el entorno virtual activado.

### Pruebas automatizadas

```bash
python -m pytest -v tests
```

### Ejecución de la aplicación

```bash
python -m streamlit run app.py
```

La aplicación estará disponible en `http://localhost:8501`.

### Funcionalidades

- Carga de imágenes JPG, JPEG y PNG.
- Preprocesamiento automático de imágenes.
- Selección individual de modelos.
- Comparación entre los modelos inicial, mejorado y optimizado.
- Visualización de categoría, confianza y latencia.
- Gráficos comparativos.
- Exportación de resultados mediante CSV.

La aplicación ejecuta las inferencias mediante CPU y reutiliza los modelos previamente entrenados, sin requerir un proceso de entrenamiento adicional.

### Modelo recomendado

Se recomienda el modelo optimizado mediante cuantización Float16, debido a su equilibrio entre rendimiento predictivo, almacenamiento y velocidad de inferencia.