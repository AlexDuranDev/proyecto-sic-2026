"""DBSCAN ponderado sobre vectores únicos, k-distance ponderada y detección de rodilla."""
import numpy as np
from sklearn.cluster import DBSCAN


def ajustar_dbscan(D: np.ndarray, pesos: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """DBSCAN con distancias precalculadas; cada vector único cuenta tantas veces como pacientes tiene."""
    modelo = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed", n_jobs=-1)
    return modelo.fit(D, sample_weight=pesos).labels_


def kdistancia_ponderada(D: np.ndarray, pesos: np.ndarray, min_samples: int) -> np.ndarray:
    """Distancia a la que cada vector reúne `min_samples` pacientes (incluidas sus propias copias)."""
    orden = np.argsort(D, axis=1, kind="stable")
    dist = np.take_along_axis(D, orden, axis=1)
    acumulado = np.cumsum(np.asarray(pesos)[orden], axis=1)
    alcanza = acumulado >= min_samples
    primera = alcanza.argmax(axis=1)
    kd = dist[np.arange(len(D)), primera].astype(np.float64)
    kd[~alcanza.any(axis=1)] = np.inf
    return kd


def curva_kdistancia(kd: np.ndarray, pesos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Curva k-distance en escala de pacientes: (pacientes acumulados, k-distance ordenada)."""
    finito = np.isfinite(kd)
    orden = np.argsort(kd[finito], kind="stable")
    return np.cumsum(np.asarray(pesos)[finito][orden]), kd[finito][orden]


def rodilla_kneedle(x: np.ndarray, y: np.ndarray) -> int:
    """Kneedle para curva creciente y convexa: punto de máxima distancia bajo la diagonal normalizada."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    return int(np.argmax(xn - yn))
