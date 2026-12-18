"""Métricas internas ponderadas por pacientes y evaluación clínica post-hoc.

Las métricas internas trabajan sobre vectores únicos con pesos y son equivalentes a calcularlas
sobre las filas expandidas (verificado contra scikit-learn en las pruebas).
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency

RUIDO = "Ruido"
CORTES_EDAD = list(range(0, 100, 5)) + [101]  # 0–4, …, 90–94, 95–100


def _sin_ruido(etiquetas: np.ndarray, *arrays):
    m = np.asarray(etiquetas) != -1
    return (np.asarray(etiquetas)[m], *[a[m] for a in arrays], m)


def _onehot(etiquetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clases, idx = np.unique(etiquetas, return_inverse=True)
    H = np.zeros((len(etiquetas), len(clases)))
    H[np.arange(len(etiquetas)), idx] = 1.0
    return H, idx


def silueta_ponderada(D: np.ndarray, etiquetas: np.ndarray, pesos: np.ndarray) -> float:
    """Silueta equivalente a la de las filas expandidas; excluye ruido; nan si hay < 2 clústeres."""
    lab, w, m = _sin_ruido(etiquetas, np.asarray(pesos, dtype=np.float64))
    if len(np.unique(lab)) < 2:
        return float("nan")
    Dm = np.asarray(D, dtype=np.float64)[np.ix_(m, m)]
    H, idx = _onehot(lab)
    S = Dm @ (H * w[:, None])            # Σ_{j∈C} w_j·D_ij
    W = (H * w[:, None]).sum(axis=0)     # pacientes por clúster
    filas = np.arange(len(lab))
    Wi = W[idx]
    a = np.divide(S[filas, idx], Wi - 1, out=np.zeros(len(lab)), where=Wi > 1)
    medias = S / W
    medias[filas, idx] = np.inf
    b = medias.min(axis=1)
    den = np.maximum(a, b)
    s = np.divide(b - a, den, out=np.zeros(len(lab)), where=den > 0)
    s[Wi <= 1] = 0.0                     # clúster de un solo paciente
    return float(np.average(s, weights=w))


def davies_bouldin_ponderado(M: np.ndarray, etiquetas: np.ndarray, pesos: np.ndarray) -> float:
    """Davies-Bouldin con centroides ponderados (espacio MinMax común); excluye ruido."""
    lab, X, w, m = _sin_ruido(etiquetas, np.asarray(M, dtype=np.float64), np.asarray(pesos, dtype=np.float64))
    if len(np.unique(lab)) < 2:
        return float("nan")
    H, idx = _onehot(lab)
    W = (H * w[:, None]).sum(axis=0)
    centroides = (H * w[:, None]).T @ X / W[:, None]
    dist = np.linalg.norm(X - centroides[idx], axis=1)
    dispersion = (H * (w * dist)[:, None]).sum(axis=0) / W
    sep = np.linalg.norm(centroides[:, None, :] - centroides[None, :, :], axis=2)
    if np.allclose(dispersion, 0) or np.allclose(sep, 0):
        return 0.0
    sep[sep == 0] = np.inf
    R = (dispersion[:, None] + dispersion[None, :]) / sep
    np.fill_diagonal(R, -np.inf)
    return float(R.max(axis=1).mean())


def _comb2(x: np.ndarray) -> np.ndarray:
    return x * (x - 1) / 2.0


def ari_ponderado(a: np.ndarray, b: np.ndarray, pesos: np.ndarray) -> float:
    """ARI equivalente al de las filas expandidas (el ruido cuenta como una etiqueta más)."""
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    T = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(T, (ia, ib), np.asarray(pesos, dtype=np.float64))
    n = T.sum()
    suma = _comb2(T).sum()
    fa, fb = _comb2(T.sum(axis=1)).sum(), _comb2(T.sum(axis=0)).sum()
    esperado = fa * fb / _comb2(n)
    maximo = (fa + fb) / 2.0
    if np.isclose(maximo, esperado):
        return 1.0
    return float((suma - esperado) / (maximo - esperado))


def ic_wilson(exitos: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confianza de Wilson para una proporción."""
    if n == 0:
        return float("nan"), float("nan")
    p = exitos / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    medio = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centro - medio), float(centro + medio)


def _nombres(etiquetas: np.ndarray) -> pd.Series:
    return pd.Series(np.asarray(etiquetas), dtype=object).where(np.asarray(etiquetas) != -1, RUIDO)


def _orden(indice) -> list:
    return sorted([i for i in indice if i != RUIDO]) + ([RUIDO] if RUIDO in indice else [])


def tabla_posthoc(etiquetas_pacientes: np.ndarray, validacion: pd.DataFrame) -> pd.DataFrame:
    """Por clúster (y ruido): n, % de la cohorte, tasas de hospitalización y defunción con IC Wilson y lift."""
    g = pd.DataFrame({"grupo": _nombres(etiquetas_pacientes).to_numpy(),
                      "hosp": validacion["HOSPITALIZADO"].to_numpy(),
                      "def": validacion["DEFUNCION"].to_numpy()})
    base = {"hosp": g["hosp"].mean(), "def": g["def"].mean()}
    filas = {}
    for nombre, sub in g.groupby("grupo"):
        n = len(sub)
        fila = {"n": n, "pct": n / len(g)}
        for d in ("hosp", "def"):
            k = int(sub[d].sum())
            fila[d] = k / n
            fila[f"{d}_lo"], fila[f"{d}_hi"] = ic_wilson(k, n)
            fila[f"lift_{d}"] = (k / n) / base[d] if base[d] > 0 else float("nan")
        filas[nombre] = fila
    t = pd.DataFrame.from_dict(filas, orient="index")
    return t.loc[_orden(t.index)]


def smr_edad(etiquetas_pacientes: np.ndarray, edad: np.ndarray, desenlace: np.ndarray,
             alfa: float = 0.05) -> pd.DataFrame:
    """Estandarización indirecta por edad (grupos quinquenales; referencia = cohorte completa).

    SMR = observados / esperados, donde esperados = Σ tasa de la cohorte en el estrato × pacientes del
    grupo en ese estrato. A diferencia del método directo, no da peso a estratos casi vacíos del grupo.
    IC exacto de Poisson para los observados. `tasa_ajustada` = SMR × tasa global.
    """
    estrato = pd.cut(np.asarray(edad), CORTES_EDAD, right=False)
    df = pd.DataFrame({"grupo": _nombres(etiquetas_pacientes).to_numpy(), "estrato": estrato,
                       "y": np.asarray(desenlace, dtype=float)})
    tasa_ref = df.groupby("estrato", observed=True)["y"].mean()
    df["esperado"] = df["estrato"].map(tasa_ref).astype(float)
    t = df.groupby("grupo").agg(observados=("y", "sum"), esperados=("esperado", "sum"))
    o, e = t["observados"], t["esperados"]
    t["smr"] = o / e
    t["smr_lo"] = np.where(o > 0, chi2.ppf(alfa / 2, 2 * o) / (2 * e), 0.0)
    t["smr_hi"] = chi2.ppf(1 - alfa / 2, 2 * (o + 1)) / (2 * e)
    t["tasa_ajustada"] = t["smr"] * df["y"].mean()
    return t.loc[_orden(t.index)]


def asociacion_chi2(etiquetas_pacientes: np.ndarray, desenlace: np.ndarray) -> tuple[float, float, float]:
    """χ² de independencia (sin corrección de Yates), valor p y V de Cramér."""
    tabla = pd.crosstab(np.asarray(etiquetas_pacientes), np.asarray(desenlace))
    chi2, p, _, _ = chi2_contingency(tabla, correction=False)
    k = min(tabla.shape) - 1
    v = np.sqrt(chi2 / (tabla.to_numpy().sum() * k)) if k > 0 else float("nan")
    return float(chi2), float(p), float(v)
