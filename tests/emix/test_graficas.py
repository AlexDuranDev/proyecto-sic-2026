"""Pruebas del guardado de figuras."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.emix.graficas import guardar_figura


def test_guardar_figura_300dpi(tmp_path):
    fig = plt.figure(figsize=(2, 2))
    fig.add_axes([0, 0, 1, 1]).plot([0, 1], [0, 1])
    ruta = guardar_figura(fig, "prueba.png", directorio=tmp_path)
    dpi_x, dpi_y = Image.open(ruta).info["dpi"]
    assert ruta.exists() and round(dpi_x) == 300 and round(dpi_y) == 300
