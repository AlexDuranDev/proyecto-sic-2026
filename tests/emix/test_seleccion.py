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


def test_rejilla_eps_contiene_rodilla(U_s1, w_s1):
    from src.emix.seleccion import rejilla_eps
    eps, rodilla = rejilla_eps(distancia_gower(U_s1), w_s1, 1107)
    assert rodilla > 0 and np.isclose(eps, rodilla).any()
    assert (eps > 0).all() and (np.diff(eps) > 0).all() and len(eps) >= 12


def test_busqueda_secuencial_igual_a_regla_completa(U_s1, w_s1):
    from src.emix.seleccion import buscar_configuracion
    reps = {"gower": distancia_gower(U_s1)}
    tabla, elegida, aris = buscar_configuracion(U_s1, w_s1, reps, fracciones=[0.005, 0.01], n_rep=10)
    assert {"silueta", "silueta_propia", "ari_mediana"} <= set(tabla.columns)
    # regla completa: ARI de TODOS los candidatos del criterio 2, con la misma semilla
    cand = tabla[tabla.n_clusters.between(3, 15) & (tabla.ruido <= 0.10)]
    completa = tabla.copy()
    for i, r in cand.iterrows():
        completa.loc[i, "ari_mediana"] = np.median(
            estabilidad_bootstrap(reps["gower"], w_s1, r.eps, int(r.min_samples), n_rep=10))
    esperada = seleccionar_configuracion(completa)
    assert elegida is not None and esperada is not None and elegida.name == esperada.name


def test_replica_excluye_vectores_ausentes():
    # Regresión del hallazgo de revisión: un vector con peso 0 en la réplica no debe unir clústeres.
    from src.emix.seleccion import ari_replica
    D = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], float)
    pesos = np.array([5, 5, 5])
    ref = np.array([0, 0, 0])                 # completo: la cadena 0–1–2 forma un solo clúster
    assert np.isclose(ari_replica(D, pesos, ref, np.array([5, 0, 5]), eps=1.0, min_samples=5), 0.0)


def test_resolver_sin_candidatos_evaluados(tabla):
    from src.emix.seleccion import resolver_configuracion
    conf, cumple = resolver_configuracion(tabla.assign(ari_mediana=np.nan), None)
    assert conf is None and cumple is False


def test_resolver_respaldo_marca_no_cumple(tabla):
    from src.emix.seleccion import resolver_configuracion
    t = tabla.assign(ari_mediana=[0.5, 0.7, np.nan])
    conf, cumple = resolver_configuracion(t, None)
    assert cumple is False and conf.ari_mediana == 0.7
