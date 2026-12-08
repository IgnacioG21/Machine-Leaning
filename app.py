
# ==========================================================
# VisionTech Solutions
# Evaluación 4 - Deep Learning
# Interfaz de clasificación de imágenes
# ==========================================================

import os
import io
import hashlib
import threading

from pathlib import Path

# La aplicación utiliza exclusivamente CPU.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import streamlit as st

from PIL import Image, ImageOps

from inferencia import (
    CLASES,
    crear_motor,
    preprocesar_imagen,
    clasificar
)


# ==========================================================
# 1. CONFIGURACIÓN GENERAL
# ==========================================================

st.set_page_config(
    page_title="VisionTech Solutions",
    page_icon="🔍",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

CARPETA_MODELOS = ROOT / "modelos"

MODELOS = {
    "Inicial": CARPETA_MODELOS / "modelo_inicial.keras",
    "Mejorado": CARPETA_MODELOS / "modelo_mejorado.keras",
    "Optimizado": CARPETA_MODELOS / "modelo_optimizado.tflite"
}

DESCRIPCIONES = {
    "Inicial": "Modelo original del docente",
    "Mejorado": "CNN definitiva - Experimento 3",
    "Optimizado": "TensorFlow Lite - Float16"
}


# ==========================================================
# 2. CARGA Y ALMACENAMIENTO DE MODELOS EN CACHÉ
# ==========================================================

@st.cache_resource(show_spinner=False)
def cargar_motor(nombre):

    ruta = MODELOS[nombre]

    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo: {ruta.name}"
        )

    motor = crear_motor(ruta)

    # Calentamiento inicial del motor.
    # No se incluye en la latencia mostrada al usuario.

    imagen_prueba = Image.new(
        "RGB",
        (32, 32),
        color=(128, 128, 128)
    )

    entrada = preprocesar_imagen(imagen_prueba)

    motor(entrada)

    # Protege el intérprete frente a accesos simultáneos.
    bloqueo = threading.Lock()

    return motor, bloqueo


# ==========================================================
# 3. CLASIFICACIÓN DE IMÁGENES
# ==========================================================

def ejecutar_clasificacion(nombre, entrada):

    motor, bloqueo = cargar_motor(nombre)

    with bloqueo:
        resultado = clasificar(motor, entrada)

    return {
        "Modelo": nombre,
        "Categoría": resultado["categoria"],
        "Confianza (%)": resultado["confianza"] * 100,
        "Latencia (ms)": resultado["latencia_ms"],
        "Tamaño (MiB)": MODELOS[nombre].stat().st_size / 1024**2
    }


# ==========================================================
# 4. ENCABEZADO
# ==========================================================

st.title("VisionTech Solutions")

st.caption(
    "Sistema inteligente de clasificación de imágenes "
    "mediante redes neuronales convolucionales"
)

col1, col2, col3 = st.columns(3)

col1.metric("Categorías disponibles", len(CLASES))
col2.metric("Modelos disponibles", len(MODELOS))
col3.metric("Motor de ejecución", "CPU")

st.divider()


# ==========================================================
# 5. BARRA LATERAL
# ==========================================================

with st.sidebar:

    st.header("VisionTech")

    st.write("Evaluación 4 — Deep Learning")

    st.subheader("Modelos")

    st.write(
        "**Inicial:** modelo proporcionado por el docente."
    )

    st.write(
        "**Mejorado:** experimento 3 definitivo."
    )

    st.write(
        "**Optimizado:** versión Float16 para inferencia."
    )

    st.divider()

    st.subheader("Categorías disponibles")

    for indice, categoria in enumerate(CLASES):
        st.write(f"{indice}. {categoria}")

    st.divider()

    st.caption(
        "Ingeniería en Informática | INACAP"
    )

    st.caption(
        "Ignacio Garrido - Gonzalo Sandoval"
    )


# ==========================================================
# 6. CARGA DE IMAGEN
# ==========================================================

st.header("01 — Carga de imagen")

archivo = st.file_uploader(
    "Selecciona una imagen para clasificar",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    help="Formatos compatibles: JPG, JPEG y PNG."
)

if archivo is None:

    st.info(
        "Carga una imagen para comenzar la clasificación."
    )

    st.stop()


# ==========================================================
# 7. VALIDACIÓN Y PREPROCESAMIENTO
# ==========================================================

contenido = archivo.getvalue()

try:

    with Image.open(io.BytesIO(contenido)) as imagen_cargada:

        if imagen_cargada.format not in ("JPEG", "PNG"):
            raise ValueError("Formato de imagen no permitido.")

        if imagen_cargada.width * imagen_cargada.height > 25_000_000:
            raise ValueError("La resolución de la imagen es demasiado alta.")

        imagen = ImageOps.exif_transpose(
            imagen_cargada
        ).convert("RGB")

    entrada = preprocesar_imagen(imagen)

except (
    OSError,
    ValueError,
    Image.DecompressionBombError
) as error:

    st.error(
        f"No fue posible procesar la imagen: {error}"
    )

    st.stop()


# Vista previa

col_original, col_procesada = st.columns(2)

with col_original:

    st.subheader("Imagen original")

    st.image(
        imagen,
        caption=archivo.name,
        width=300
    )

    st.caption(
        f"Resolución original: "
        f"{imagen.width} × {imagen.height} píxeles"
    )

with col_procesada:

    st.subheader("Imagen preprocesada")

    vista = Image.fromarray(
        (entrada[0] * 255).round().astype("uint8")
    )

    vista = vista.resize(
        (256, 256),
        Image.Resampling.NEAREST
    )

    st.image(
        vista,
        caption="Entrada real del modelo: 32 × 32 RGB",
        width=256
    )

    st.caption(
        f"Dimensiones del tensor: {entrada.shape}"
    )


# ==========================================================
# 8. CONFIGURACIÓN DE LA CLASIFICACIÓN
# ==========================================================

st.divider()

st.header("02 — Configuración")

modo = st.radio(
    "Modo de clasificación",
    options=[
        "Modelo individual",
        "Comparar los tres modelos"
    ],
    horizontal=True,
    index=1
)

if modo == "Modelo individual":

    seleccionado = st.selectbox(
        "Selecciona el modelo",
        options=list(MODELOS.keys()),
        index=2
    )

    modelos_seleccionados = [seleccionado]

    st.caption(DESCRIPCIONES[seleccionado])

else:

    modelos_seleccionados = list(MODELOS.keys())

    st.info(
        "La misma imagen será procesada por los tres modelos "
        "para comparar sus resultados."
    )


# Identificador para evitar mostrar resultados
# de una imagen o configuración anterior.

identificador = (
    hashlib.sha256(contenido).hexdigest(),
    tuple(modelos_seleccionados)
)

if "identificador" not in st.session_state:
    st.session_state.identificador = None

if "resultados" not in st.session_state:
    st.session_state.resultados = None

if st.session_state.identificador != identificador:

    st.session_state.resultados = None

    st.session_state.identificador = identificador


# ==========================================================
# 9. EJECUTAR INFERENCIA
# ==========================================================

if st.button(
    "Clasificar imagen",
    type="primary",
    width="stretch"
):

    st.session_state.resultados = None

    resultados = []

    try:

        with st.spinner("Clasificando imagen..."):

            for nombre in modelos_seleccionados:

                resultado = ejecutar_clasificacion(
                    nombre,
                    entrada
                )

                resultados.append(resultado)

        st.session_state.resultados = resultados

    except Exception as error:

        st.error(
            f"Error durante la clasificación: {error}"
        )

        st.stop()


# ==========================================================
# 10. VISUALIZACIÓN DE RESULTADOS
# ==========================================================

if st.session_state.resultados:

    st.divider()

    st.header("03 — Resultados de clasificación")

    st.success("Clasificación completada correctamente.")

    resultados = st.session_state.resultados

    columnas = st.columns(len(resultados))

    for columna, resultado in zip(columnas, resultados):

        with columna:

            with st.container(border=True):

                nombre = resultado["Modelo"]

                st.subheader(nombre)

                st.caption(DESCRIPCIONES[nombre])

                st.metric(
                    "Categoría predicha",
                    resultado["Categoría"]
                )

                st.metric(
                    "Confianza",
                    f'{resultado["Confianza (%)"]:.2f}%'
                )

                st.progress(
                    float(resultado["Confianza (%)"] / 100)
                )

                st.metric(
                    "Latencia de inferencia",
                    f'{resultado["Latencia (ms)"]:.2f} ms'
                )

                st.caption(
                    f'Tamaño del modelo: '
                    f'{resultado["Tamaño (MiB)"]:.4f} MiB'
                )


    # ======================================================
    # 11. TABLA COMPARATIVA
    # ======================================================

    df = pd.DataFrame(resultados)

    st.subheader("Resumen de resultados")

    st.dataframe(
        df.round(4),
        hide_index=True,
        width="stretch"
    )

    if len(df) > 1:

        st.subheader("Comparación de latencia")

        st.bar_chart(
            df.set_index("Modelo")["Latencia (ms)"]
        )

        st.subheader("Comparación de confianza")

        st.bar_chart(
            df.set_index("Modelo")["Confianza (%)"]
        )

        mas_rapido = df.loc[
            df["Latencia (ms)"].idxmin()
        ]

        st.info(
            f'El modelo más rápido en esta ejecución fue '
            f'{mas_rapido["Modelo"]}, con una latencia de '
            f'{mas_rapido["Latencia (ms)"]:.2f} ms.'
        )


    # ======================================================
    # 12. EXPORTACIÓN DE RESULTADOS
    # ======================================================

    st.subheader("Exportar evidencia")

    categoria_real = st.selectbox(
        "Categoría real conocida (opcional)",
        options=["No indicada"] + CLASES,
        help="Solo para registrar evidencias de pruebas."
    )

    df_exportacion = df.copy()

    df_exportacion.insert(
        0,
        "Imagen",
        archivo.name
    )

    df_exportacion["Categoría real"] = categoria_real

    csv = df_exportacion.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Descargar resultados CSV",
        data=csv,
        file_name=(
            f"clasificacion_{identificador[0][:8]}.csv"
        ),
        mime="text/csv"
    )

    st.caption(
        "La confianza representa la puntuación asignada "
        "por el modelo a la categoría predicha y no garantiza "
        "que la clasificación sea correcta."
    )

    st.caption(
        "La latencia excluye la carga del modelo, el "
        "calentamiento inicial y el preprocesamiento de la imagen."
    )


# ==========================================================
# 13. PIE DE PÁGINA
# ==========================================================

st.divider()

st.caption(
    "VisionTech Solutions | Evaluación 4 - Deep Learning | INACAP"
)
