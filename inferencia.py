
"""Motor de inferencia RGB de VisionTech Solutions (Keras y LiteRT)."""
from pathlib import Path
import hashlib
import json
import zipfile
import time
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow import keras

CLASES = ["Avión","Automóvil","Pájaro","Gato","Ciervo","Perro","Rana","Caballo","Barco","Camión"]
HASH_INICIAL = "0514638b2b18ee2953f94d4ee46b2ba73f97f5f04168b29a2c315d1e8e245f55"

def preprocesar_imagen(imagen):
    """PIL -> lote RGB float32 (1,32,32,3) normalizado a [0,1]."""
    rgb=ImageOps.exif_transpose(imagen).convert("RGB").resize((32,32),Image.Resampling.BILINEAR)
    return np.asarray(rgb,dtype=np.float32)[None,...]/255.0

def validar_entrada(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=4 or x.shape[1:]!=(32,32,3) or len(x)==0:
        raise ValueError("Se requiere un lote no vacío (N,32,32,3)")
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError("Entrada no finita o fuera de [0,1]")
    return x

def corregir_config(obj):
    if isinstance(obj,dict):
        for clave in ("input_axes","output_axes"):
            if clave in obj and obj[clave] is None: obj.pop(clave)
        for v in obj.values(): corregir_config(v)
    elif isinstance(obj,list):
        for v in obj: corregir_config(v)

def cargar_keras(ruta,compatible=None):
    ruta=Path(ruta)
    if ruta.name=="modelo_inicial.keras":
        if hashlib.sha256(ruta.read_bytes()).hexdigest()!=HASH_INICIAL:
            raise ValueError("El modelo inicial no coincide con el archivo docente")
        # Generar copia compatible sin cambiar el original; se puede usar un directorio temporal.
        if compatible is None:
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                return cargar_keras(ruta,Path(d)/"modelo_inicial_compatible.keras")
        compatible=Path(compatible)
        with zipfile.ZipFile(ruta) as z, zipfile.ZipFile(compatible,"w") as w:
            for miembro in z.infolist():
                datos=z.read(miembro.filename)
                if miembro.filename=="config.json":
                    cfg=json.loads(datos); corregir_config(cfg); datos=json.dumps(cfg).encode()
                w.writestr(miembro,datos)
        ruta=compatible
    with tf.device("/CPU:0"):
        return keras.models.load_model(ruta,compile=False)

class MotorKeras:
    def __init__(self,ruta):
        self.modelo=cargar_keras(ruta)
    def __call__(self,x):
        x=validar_entrada(x)
        with tf.device("/CPU:0"):
            return self.modelo(tf.convert_to_tensor(x),training=False).numpy()

class MotorLite:
    def __init__(self,ruta,hilos=2):
        self.ruta=Path(ruta); self.hilos=hilos
        try:
            Interpreter=tf.lite.Interpreter
        except AttributeError:
            from ai_edge_litert.interpreter import Interpreter
        self.interprete=Interpreter(model_path=str(self.ruta),num_threads=hilos)
        self.interprete.allocate_tensors()
        self._detalles()
    def _detalles(self):
        self.entrada=self.interprete.get_input_details()[0]
        self.salida=self.interprete.get_output_details()[0]
        self.lote=int(self.entrada["shape"][0])
        if tuple(self.entrada["shape"][1:])!=(32,32,3): raise ValueError("Entrada TFLite incompatible")
    def _redimensionar(self,n):
        if n!=self.lote:
            self.interprete.resize_tensor_input(self.entrada["index"],[n,32,32,3],strict=False)
            self.interprete.allocate_tensors(); self._detalles()
    def __call__(self,x):
        x=validar_entrada(x)
        self._redimensionar(len(x))
        d=self.entrada
        if np.issubdtype(d["dtype"],np.integer):
            s,z=d["quantization"]
            if s<=0: raise ValueError("Escala de entrada inválida")
            lim=np.iinfo(d["dtype"])
            x=np.clip(np.rint(x/s+z),lim.min,lim.max).astype(d["dtype"])
        else: x=x.astype(d["dtype"],copy=False)
        self.interprete.set_tensor(d["index"],x)
        self.interprete.invoke()
        d=self.salida; p=self.interprete.get_tensor(d["index"])
        if np.issubdtype(d["dtype"],np.integer):
            s,z=d["quantization"]
            if s<=0: raise ValueError("Escala de salida inválida")
            p=(p.astype(np.float32)-z)*s
        return p

def crear_motor(ruta,hilos=2):
    ruta=Path(ruta)
    return MotorLite(ruta,hilos) if ruta.suffix==".tflite" else MotorKeras(ruta)

def clasificar(motor,imagen):
    """Mide inferencia, excluyendo carga de modelo y preprocesamiento PIL."""
    inicio=time.perf_counter(); p=np.asarray(motor(imagen)); ms=(time.perf_counter()-inicio)*1000
    if p.shape!=(1,10) or not np.isfinite(p).all(): raise ValueError("Predicción inválida")
    i=int(np.argmax(p[0]))
    return {"indice":i,"categoria":CLASES[i],"confianza":float(np.clip(p[0,i],0,1)),"latencia_ms":ms}
