"""Pruebas de las representaciones y distancias."""
import numpy as np
import pandas as pd

from src.emix.datos import BASALES_S1, FUGA
from src.emix.distancias import (
    distancia_bloques, distancia_euclidiana, distancia_gower, matriz_minmax, matriz_zscore,
)


def test_gower_propiedades(U_s1):
    D = distancia_gower(U_s1)
    assert D.dtype == np.float32
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0) and D.min() >= 0 and D.max() <= 1


def test_cambio_de_sexo_cuenta_como_una_variable():
    U = pd.DataFrame([[30, 1, 0, 0, 0, 0, 0, 0], [30, 0, 1, 0, 0, 0, 0, 0]], columns=BASALES_S1)
    assert np.isclose(distancia_bloques(U, lam=0.0)[0, 1], 1 / 5)  # 5 variables binarias en S1


def test_cambio_de_institucion_cuenta_como_una_variable():
    cols = BASALES_S1 + FUGA
    a = [30, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    b = [30, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    U = pd.DataFrame([a, b], columns=cols)
    assert np.isclose(distancia_bloques(U, lam=0.0)[0, 1], 1 / 7)  # S3: perfil, 4 binarias, hemorrágicos, institución


def test_gower_es_bloques_con_peso_igual(U_s1):
    assert np.allclose(distancia_gower(U_s1), distancia_bloques(U_s1, lam=1 / 6))


def test_zscore_ponderado(U_s1, w_s1):
    Z = matriz_zscore(U_s1, w_s1)
    assert np.allclose(np.average(Z, axis=0, weights=w_s1), 0, atol=1e-4)
    i = BASALES_S1.index("OTRA_COMORB")
    assert np.isclose(Z[U_s1.OTRA_COMORB.values == 1, i].max(), 18.67, atol=0.05)


def test_minmax_y_euclidiana():
    U = pd.DataFrame([[0, 1, 0, 0, 0, 0, 0, 0], [100, 1, 0, 0, 0, 0, 0, 1]], columns=BASALES_S1)
    M = matriz_minmax(U)
    assert M[1, 0] == 1.0 and np.isclose(distancia_euclidiana(M)[0, 1], np.sqrt(2))
