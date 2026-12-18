"""Pruebas de métricas ponderadas y evaluación post-hoc."""
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

from src.emix.evaluacion import (
    ari_ponderado, asociacion_chi2, davies_bouldin_ponderado, ic_wilson,
    silueta_ponderada, tabla_posthoc, tasas_estandarizadas_edad,
)


@pytest.fixture
def sintetico():
    rng = np.random.default_rng(42)
    P = rng.random((40, 3))
    w = rng.integers(1, 6, 40)
    lab = rng.integers(0, 3, 40)
    rep = np.repeat(np.arange(40), w)
    return P, w, lab, rep, squareform(pdist(P))


def test_silueta_ponderada_igual_a_sklearn_expandido(sintetico):
    P, w, lab, rep, D = sintetico
    esperado = silhouette_score(D[rep][:, rep], lab[rep], metric="precomputed")
    assert np.isclose(silueta_ponderada(D, lab, w), esperado)


def test_silueta_excluye_ruido(sintetico):
    P, w, lab, rep, D = sintetico
    con_ruido = lab.copy(); con_ruido[:5] = -1
    m = con_ruido != -1
    assert np.isclose(silueta_ponderada(D, con_ruido, w), silueta_ponderada(D[m][:, m], lab[m], w[m]))


def test_davies_bouldin_igual_a_sklearn_expandido(sintetico):
    P, w, lab, rep, D = sintetico
    assert np.isclose(davies_bouldin_ponderado(P, lab, w), davies_bouldin_score(P[rep], lab[rep]))


def test_ari_igual_a_sklearn_expandido(sintetico):
    P, w, lab, rep, D = sintetico
    otra = np.random.default_rng(7).integers(-1, 3, 40)
    assert np.isclose(ari_ponderado(lab, otra, w), adjusted_rand_score(lab[rep], otra[rep]))


def test_metricas_nan_con_todo_ruido_o_un_cluster(sintetico):
    P, w, lab, rep, D = sintetico
    for etiquetas in (np.full(40, -1), np.zeros(40, int)):
        assert np.isnan(silueta_ponderada(D, etiquetas, w))
        assert np.isnan(davies_bouldin_ponderado(P, etiquetas, w))


def test_ic_wilson_valor_conocido():
    lo, hi = ic_wilson(10, 100)
    assert np.isclose(lo, 0.0552, atol=1e-4) and np.isclose(hi, 0.1744, atol=1e-4)


def test_estandarizacion_neutraliza_edad():
    rng = np.random.default_rng(0)
    edad = rng.integers(0, 40, 200_000)
    # mismas edades posibles, pero el clúster 1 concentra a los mayores
    etiquetas = (rng.random(edad.size) < edad / 39).astype(int)
    desenlace = rng.random(edad.size) < (0.05 + 0.004 * edad)          # riesgo que solo depende de la edad
    crudas = pd.Series(desenlace).groupby(etiquetas).mean()
    tasas = tasas_estandarizadas_edad(etiquetas, edad, desenlace)
    assert abs(crudas.loc[0] - crudas.loc[1]) > 0.03                    # sin ajustar difieren
    assert abs(tasas.loc[0] - tasas.loc[1]) < 0.01                      # ajustadas por edad coinciden


def test_tabla_posthoc_ruido_y_lift():
    V = pd.DataFrame({"HOSPITALIZADO": [1, 0, 1, 0], "DEFUNCION": [0, 0, 1, 0]})
    t = tabla_posthoc(np.array([-1, 0, 0, 1]), V)
    assert "Ruido" in t.index and t.loc[0, "n"] == 2
    assert np.isclose(t.loc[0, "hosp"], 0.5) and np.isclose(t.loc[0, "lift_hosp"], 0.5 / 0.5)
    assert np.isclose(t.loc[0, "lift_def"], 0.5 / 0.25)
    assert {"hosp_lo", "hosp_hi", "def_lo", "def_hi", "pct"} <= set(t.columns)


def test_asociacion_chi2_v_cramer_perfecta():
    et = np.repeat([0, 1], 500); y = et.copy()
    chi2, p, v = asociacion_chi2(et, y)
    assert p < 1e-10 and np.isclose(v, 1.0, atol=0.01)
