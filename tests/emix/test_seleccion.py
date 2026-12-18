"""Pruebas de la búsqueda en rejilla, la estabilidad bootstrap y la regla de selección."""
import numpy as np
import pandas as pd
import pytest

from src.emix.distancias import distancia_gower, matriz_minmax
from src.emix.seleccion import estabilidad_bootstrap, evaluar_rejilla, seleccionar_configuracion


@pytest.fixture
def tabla():
    return pd.DataFrame({"n_clusters": [5, 5, 20], "ruido": [.05, .05, .01], "silueta": [.4, .6, .9],
                         "davies_bouldin": [1, 1, 1], "ari_mediana": [.9, .7, .99]})


def test_rejilla_columnas_y_ruido_en_0_1(U_s1, w_s1):
    t = evaluar_rejilla(distancia_gower(U_s1), matriz_minmax(U_s1), w_s1, [0.02, 0.05], [221, 1107], "gower")
    assert len(t) == 4
    assert list(t.columns) == ["representacion", "eps", "min_samples", "n_clusters", "ruido", "silueta", "davies_bouldin"]
    assert t.ruido.between(0, 1).all() and (t.representacion == "gower").all()


def test_bootstrap_con_pesos_cero_no_falla():
    w = np.array([1000, 1000, 1]); D = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    ari = estabilidad_bootstrap(D, w, 0.1, 50, n_rep=20)
    assert len(ari) == 20 and np.isfinite(ari).all()
    assert np.allclose(ari, 1.0)   # estructura nítida: dos grupos grandes y un punto aislado


def test_seleccion_aplica_umbrales_en_orden(tabla):
    assert seleccionar_configuracion(tabla).silueta == .4   # la de .6 no es estable; la de .9 tiene 20 clústeres


def test_seleccion_desempata_con_davies_bouldin(tabla):
    t = tabla.assign(silueta=[.5, .5, .5], ari_mediana=[.9, .9, .9], davies_bouldin=[2.0, 1.0, 0.1])
    assert seleccionar_configuracion(t).davies_bouldin == 1.0


def test_seleccion_devuelve_none_si_nada_cumple(tabla):
    assert seleccionar_configuracion(tabla.assign(ari_mediana=0.1)) is None
