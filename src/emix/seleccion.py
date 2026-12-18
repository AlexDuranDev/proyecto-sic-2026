"""Búsqueda en rejilla, estabilidad bootstrap y regla de selección preregistrada (diseño §6.4).

La regla se fija antes de mirar los desenlaces: solo usa criterios internos.
"""
import numpy as np
import pandas as pd

from src.emix.dbscan_ponderado import ajustar_dbscan
from src.emix.evaluacion import ari_ponderado, davies_bouldin_ponderado, silueta_ponderada

FRACCIONES_MIN_SAMPLES = [0.0005, 0.001, 0.0025, 0.005, 0.01]
UMBRALES = {"ari_min": 0.80, "k_min": 3, "k_max": 15, "ruido_max": 0.10}


def evaluar_rejilla(D: np.ndarray, M: np.ndarray, pesos: np.ndarray, eps_valores, min_samples_valores,
                    representacion: str) -> pd.DataFrame:
    """Ajusta DBSCAN en cada (eps, min_samples) y resume clústeres, ruido y métricas internas."""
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
        rep = ajustar_dbscan(D, w_rep, eps, min_samples)
        aris[r] = ari_ponderado(ref, rep, pesos)   # se compara sobre la cohorte original
    return aris


def seleccionar_configuracion(tabla: pd.DataFrame) -> pd.Series | None:
    """Aplica la regla §6.4: estabilidad, nº de clústeres y ruido; luego máxima silueta (desempate DB)."""
    u = UMBRALES
    ok = tabla[(tabla["ari_mediana"] >= u["ari_min"])
               & tabla["n_clusters"].between(u["k_min"], u["k_max"])
               & (tabla["ruido"] <= u["ruido_max"])]
    if ok.empty:
        return None
    return ok.sort_values(["silueta", "davies_bouldin"], ascending=[False, True]).iloc[0]
