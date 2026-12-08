
import sys
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inferencia import crear_motor, preprocesar_imagen, clasificar, validar_entrada

ARCHIVOS=["modelo_inicial.keras","modelo_mejorado.keras","modelo_optimizado.tflite"]
@pytest.fixture(scope="module",params=ARCHIVOS)
def motor(request):
    ruta=ROOT/"modelos"/request.param
    assert ruta.is_file() and ruta.stat().st_size>0
    return crear_motor(ruta)

def test_preprocesamiento_rgb():
    imagen=Image.new("L",(64,48),128)
    x=preprocesar_imagen(imagen)
    assert x.shape==(1,32,32,3) and x.dtype==np.float32
    assert np.isfinite(x).all() and 0<=x.min()<=x.max()<=1

@pytest.mark.parametrize("x",[np.zeros((32,32,3)),np.full((1,32,32,3),2),np.full((1,32,32,3),np.nan)])
def test_entrada_invalida(x):
    with pytest.raises(ValueError): validar_entrada(x)

def test_carga_y_prediccion(motor):
    x=np.zeros((1,32,32,3),dtype=np.float32)
    p=np.asarray(motor(x))
    assert p.shape==(1,10) and np.isfinite(p).all()
    assert p.min()>=-0.02 and p.max()<=1.02
    assert np.isclose(p.sum(),1,atol=0.05)

def test_categoria_valida(motor):
    x=np.full((1,32,32,3),.5,dtype=np.float32)
    r=clasificar(motor,x)
    assert 0<=r["indice"]<10 and 0<=r["confianza"]<=1
    assert np.isfinite(r["latencia_ms"]) and r["latencia_ms"]>0
