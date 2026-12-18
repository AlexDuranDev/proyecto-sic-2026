"""Búsqueda en rejilla, estabilidad bootstrap y regla de selección preregistrada (diseño §6.4).

La regla se fija antes de mirar los desenlaces: solo usa criterios internos.
"""
import numpy as np
import pandas as pd

from src.emix.dbscan_ponderado import ajustar_dbscan, curva_kdistancia, kdistancia_ponderada, rodilla_kneedle
from src.emix.distancias import distancia_gower, matriz_minmax
from src.emix.evaluacion import ari_ponderado, davies_bouldin_ponderado, silueta_ponderada

FRACCIONES_MIN_SAMPLES = [0.0005, 0.001, 0.0025, 0.005, 0.01]
UMBRALES = {"ari_min": 0.80, "k_min": 3, "k_max": 15, "ruido_max": 0.10}


def evaluar_rejilla(D: np.ndarray, M: np.ndarray, pesos: np.ndarray, eps_valores, min_samples_valores,
                    representacion: str, D_silueta: np.ndarray | None = None) -> pd.DataFrame:
    """Ajusta DBSCAN en cada (eps, min_samples) y resume clústeres, ruido y métricas internas.

    Con `D_silueta` (métrica común), `silueta` se mide ahí y la de la propia métrica va a `silueta_propia`.
    """
    pesos = np.asarray(pesos)
    filas = []
    for ms in min_samples_valores:
        for eps in eps_valores:
            lab = ajustar_dbscan(D, pesos, float(eps), int(ms))
            filas.append({
                "representacion": representacion, "eps": float(eps), "min_samples": int(ms),
                "n_clusters": int(len(set(lab)) - (-1 in lab)),
                "ruido": float(pesos[lab == -1].sum() / pesos.sum()),
                "silueta": silueta_ponderada(D, lab, pesos),
                "davies_bouldin": davies_bouldin_ponderado(M, lab, pesos),
            })
            if D_silueta is not None:
                filas[-1]["silueta_propia"] = filas[-1]["silueta"]
                filas[-1]["silueta"] = silueta_ponderada(D_silueta, lab, pesos)
    return pd.DataFrame(filas)


def estabilidad_bootstrap(D: np.ndarray, pesos: np.ndarray, eps: float, min_samples: int,
                          n_rep: int = 200, semilla: int = 42) -> np.ndarray:
    """ARI entre la partición de referencia y la de cada remuestreo multinomial de pacientes."""
    pesos = np.asarray(pesos)
    rng = np.random.default_rng(semilla)
    ref = ajustar_dbscan(D, pesos, eps, min_samples)
    total = int(pesos.sum())
    aris = np.empty(n_rep)
    for r in range(n_rep):
        w_rep = rng.multinomial(total, pesos / pesos.sum())
        aris[r] = ari_replica(D, pesos, ref, w_rep, eps, min_samples)
    return aris


def ari_replica(D: np.ndarray, pesos: np.ndarray, ref: np.ndarray, w_rep: np.ndarray,
                eps: float, min_samples: int) -> float:
    """ARI de una réplica: los vectores ausentes (peso 0) se excluyen del ajuste y de la comparación.

    Si se dejaran con peso 0, sklearn los seguiría tratando como núcleo y podrían unir clústeres.
    """
    m = np.asarray(w_rep) > 0
    rep = ajustar_dbscan(D[np.ix_(m, m)], np.asarray(w_rep)[m], eps, min_samples)
    return ari_ponderado(np.asarray(ref)[m], rep, np.asarray(pesos)[m])


def _cumple_forma(tabla: pd.DataFrame) -> pd.Series:
    u = UMBRALES
    return tabla["n_clusters"].between(u["k_min"], u["k_max"]) & (tabla["ruido"] <= u["ruido_max"])


def _ordenar(tabla: pd.DataFrame) -> pd.DataFrame:
    return tabla.sort_values(["silueta", "davies_bouldin"], ascending=[False, True], kind="stable")


def seleccionar_configuracion(tabla: pd.DataFrame) -> pd.Series | None:
    """Aplica la regla §6.4: estabilidad, nº de clústeres y ruido; luego máxima silueta (desempate DB)."""
    ok = tabla[(tabla["ari_mediana"] >= UMBRALES["ari_min"]) & _cumple_forma(tabla)]
    if ok.empty:
        return None
    return _ordenar(ok).iloc[0]


def resolver_configuracion(tabla: pd.DataFrame, elegida: pd.Series | None) -> tuple[pd.Series | None, bool]:
    """Devuelve (configuración, cumple_regla). Sin elegida, usa la más estable evaluada, marcada como no cumple;
    si no se evaluó ninguna (nada cumple la forma), devuelve (None, False)."""
    if elegida is not None:
        return elegida, True
    evaluadas = tabla.dropna(subset=["ari_mediana"])
    if evaluadas.empty:
        return None, False
    return evaluadas.sort_values("ari_mediana", ascending=False, kind="stable").iloc[0], False


def rejilla_eps(D: np.ndarray, pesos: np.ndarray, min_samples: int) -> tuple[np.ndarray, float]:
    """eps = rodilla × {0.5…1.5} ∪ 12 valores geométricos entre los percentiles 5 y 95 de la k-distance > 0."""
    x, y = curva_kdistancia(kdistancia_ponderada(D, pesos, min_samples), pesos)
    rodilla = float(y[rodilla_kneedle(x, y)])
    positivos = y[y > 0]
    lo, hi = np.quantile(positivos, [0.05, 0.95])
    eps = np.r_[rodilla * np.array([0.5, 0.75, 1.0, 1.25, 1.5]), np.geomspace(lo, hi, 12)]
    eps = np.unique(np.round(eps, 8))
    return eps[eps > 0], rodilla


def buscar_configuracion(U: pd.DataFrame, pesos: np.ndarray, representaciones: dict[str, np.ndarray],
                         fracciones=FRACCIONES_MIN_SAMPLES, n_rep: int = 200,
                         semilla: int = 42) -> tuple[pd.DataFrame, pd.Series | None, dict]:
    """Rejilla en todas las representaciones + regla §6.4 (silueta común en Gower).

    La estabilidad se evalúa en el orden de la regla y se detiene en el primer candidato estable:
    da el mismo resultado que evaluar todos, con una fracción del costo.
    """
    pesos = np.asarray(pesos)
    D_comun, M = distancia_gower(U), matriz_minmax(U)
    n = int(pesos.sum())
    tablas = []
    for nombre, D in representaciones.items():
        for f in fracciones:
            ms = max(2, round(f * n))
            eps, rodilla = rejilla_eps(D, pesos, ms)
            t = evaluar_rejilla(D, M, pesos, eps, [ms], nombre, D_silueta=D_comun)
            tablas.append(t.assign(fraccion=f, rodilla=rodilla))
    tabla = pd.concat(tablas, ignore_index=True)
    tabla["ari_mediana"] = np.nan
    aris = {}
    for i, r in _ordenar(tabla[_cumple_forma(tabla)]).iterrows():
        aris[i] = estabilidad_bootstrap(representaciones[r.representacion], pesos, r.eps,
                                        int(r.min_samples), n_rep=n_rep, semilla=semilla)
        tabla.loc[i, "ari_mediana"] = float(np.median(aris[i]))
        if tabla.loc[i, "ari_mediana"] >= UMBRALES["ari_min"]:
            break
    return tabla, seleccionar_configuracion(tabla), aris
