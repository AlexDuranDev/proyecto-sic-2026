"""Pruebas de DBSCAN ponderado: equivalencia exacta, k-distance ponderada y rodilla."""
import numpy as np
import pytest
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score

from src.emix.datos import BASALES_S1, comprimir, construir_escenario, expandir
from src.emix.dbscan_ponderado import ajustar_dbscan, curva_kdistancia, kdistancia_ponderada, rodilla_kneedle
from src.emix.distancias import distancia_euclidiana, matriz_minmax


# eps lejos de múltiplos de 0.01 para evitar empates en float32 en el borde de eps
@pytest.mark.parametrize("eps,ms", [(0.025, 30), (0.055, 100), (0.015, 15), (0.305, 500)])
def test_equivalencia_ponderado_vs_filas(X_limpio, eps, ms):
    s = construir_escenario(X_limpio, "S1").sample(30000, random_state=42)
    U, w, inv = comprimir(s)
    filas = DBSCAN(eps=eps, min_samples=ms).fit_predict(matriz_minmax(s[BASALES_S1]))
    pond = expandir(ajustar_dbscan(distancia_euclidiana(matriz_minmax(U)), w, eps, ms), inv)
    assert np.isclose(adjusted_rand_score(filas, pond), 1.0) and ((filas == -1) == (pond == -1)).all()


def test_min_samples_mayor_al_total_todo_ruido():
    assert (ajustar_dbscan(np.zeros((3, 3)), np.array([1, 1, 1]), 0.1, 10) == -1).all()


def test_kdistancia_ponderada_cuenta_pesos():
    D = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], float)
    assert list(kdistancia_ponderada(D, np.array([5, 1, 1]), 5)) == [0, 1, 2]


def test_kdistancia_inalcanzable_es_inf_y_curva_lo_excluye():
    D = np.array([[0, 1], [1, 0]], float)
    kd = kdistancia_ponderada(D, np.array([1, 1]), 5)
    assert np.isinf(kd).all()
    x, y = curva_kdistancia(np.array([0.3, np.inf, 0.1]), np.array([2, 5, 3]))
    assert list(y) == [0.1, 0.3] and list(x) == [3, 5]


def test_rodilla_curva_sintetica():
    x = np.linspace(0, 1, 101)
    y = np.where(x < 0.8, 0.1 * x, 0.08 + 5 * (x - 0.8))
    assert abs(rodilla_kneedle(x, y) - 80) <= 2
