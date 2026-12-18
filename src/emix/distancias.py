"""Representaciones y matrices de distancia sobre los vectores únicos.

Todas las matrices n×n se calculan sobre los ~1,366 vectores únicos (unos 7.5 MB en float32),
nunca sobre las 221 mil filas.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

RANGO_EDAD = 100.0
# Bloques one-hot: un cambio de categoría altera 2 columnas, así que cada una pesa ½
PREFIJOS_ONE_HOT = ("PERFIL_", "INST_")


def _binarias(U: pd.DataFrame) -> list[str]:
    return [c for c in U.columns if c != "EDAD"]


def _pesos_binarias(cols: list[str]) -> np.ndarray:
    return np.array([0.5 if c.startswith(PREFIJOS_ONE_HOT) else 1.0 for c in cols])


def _n_variables(cols: list[str]) -> int:
    """Número de variables binarias: cada bloque one-hot presente cuenta como una sola."""
    bloques = {p for p in PREFIJOS_ONE_HOT for c in cols if c.startswith(p)}
    return sum(not c.startswith(PREFIJOS_ONE_HOT) for c in cols) + len(bloques)


def matriz_minmax(U: pd.DataFrame) -> np.ndarray:
    """EDAD/100 (rango teórico 0–100) y binarias sin cambio."""
    M = U.to_numpy(dtype=np.float64).copy()
    M[:, list(U.columns).index("EDAD")] /= RANGO_EDAD
    return M.astype(np.float32)


def matriz_zscore(U: pd.DataFrame, pesos: np.ndarray) -> np.ndarray:
    """z-score con media y desviación ponderadas por número de pacientes."""
    M = U.to_numpy(dtype=np.float64)
    media = np.average(M, axis=0, weights=pesos)
    desv = np.sqrt(np.average((M - media) ** 2, axis=0, weights=pesos))
    return ((M - media) / np.where(desv > 0, desv, 1.0)).astype(np.float32)


def distancia_euclidiana(M: np.ndarray) -> np.ndarray:
    return cdist(M, M, metric="euclidean").astype(np.float32)


def distancia_bloques(U: pd.DataFrame, lam: float) -> np.ndarray:
    """lam·|Δedad|/100 + (1−lam)·D_bin, con D_bin = desacuerdos promedio por variable."""
    edad = U[["EDAD"]].to_numpy(dtype=np.float64) / RANGO_EDAD
    cols = _binarias(U)
    d_edad = cdist(edad, edad, metric="cityblock")
    w = _pesos_binarias(cols)
    B = U[cols].to_numpy(dtype=np.float64)
    # hamming ponderado devuelve Σw·desacuerdo / Σw; se reescala para dividir entre el nº de variables
    d_bin = cdist(B, B, metric="hamming", w=w) * w.sum() / _n_variables(cols)
    return (lam * d_edad + (1 - lam) * d_bin).astype(np.float32)


def distancia_gower(U: pd.DataFrame) -> np.ndarray:
    """Gower: la edad pesa lo mismo que cada variable binaria (bloques one-hot = 1 variable)."""
    k = _n_variables(_binarias(U))
    return distancia_bloques(U, lam=1.0 / (1.0 + k))
