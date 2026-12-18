"""Carga de datos, escenarios de variables y compresión a vectores únicos con pesos.

Con solo ~1,366 vectores basales distintos entre 221 mil pacientes, DBSCAN ponderado
sobre los únicos (sample_weight = conteo) reproduce exactamente el resultado sobre las filas.
"""
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]

PERFILES = ["PERFIL_HOMBRE", "PERFIL_MUJER_NO_EMBARAZADA", "PERFIL_MUJER_EMBARAZADA"]
BASALES_S1 = ["EDAD", *PERFILES, "INDIGENA", "DIABETES", "HIPERTENSION", "OTRA_COMORB"]
COMORB_DESAGREGADAS = ["ENFERMEDAD_ULC_PEPTICA", "ENFERMEDAD_RENAL", "INMUNOSUPR", "CIRROSIS_HEPATICA"]
FUGA = ["HEMORRAGICOS", "INST_IMSS", "INST_SSA", "INST_ISSSTE", "INST_IMSS_BIENESTAR", "INST_OTRAS"]


def cargar_datos(raiz: Path = RAIZ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (agrupamiento, validación) y verifica que los ID estén alineados fila a fila."""
    X = pd.read_csv(raiz / "data" / "processed" / "dengue_agrupamiento.csv")
    V = pd.read_csv(raiz / "data" / "processed" / "dengue_validacion.csv")
    if len(X) != len(V) or not (X["ID_REGISTRO"].to_numpy() == V["ID_REGISTRO"].to_numpy()).all():
        raise ValueError("Los ID_REGISTRO de agrupamiento y validación no están alineados")
    return X, V


def excluir_inconsistencias(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Index]:
    """Quita embarazadas con edad < 12 (registro inconsistente). Devuelve (X filtrado, IDs excluidos)."""
    malo = (X["PERFIL_MUJER_EMBARAZADA"] == 1) & (X["EDAD"] < 12)
    return X.loc[~malo].reset_index(drop=True), pd.Index(X.loc[malo, "ID_REGISTRO"])


def _comorbilidades_desagregadas(ids: pd.Series, raiz: Path) -> pd.DataFrame:
    crudo = pd.read_csv(raiz / "dengue_abierto.csv", encoding="latin-1",
                        usecols=["ID_REGISTRO", *COMORB_DESAGREGADAS])
    unido = pd.DataFrame({"ID_REGISTRO": ids.to_numpy()}).merge(crudo, on="ID_REGISTRO", how="left")
    faltan = unido[COMORB_DESAGREGADAS].isna().any(axis=1).sum()
    if faltan:
        raise ValueError(f"{faltan} ID_REGISTRO no se encontraron en el crudo dengue_abierto.csv")
    return (unido[COMORB_DESAGREGADAS] == 1).astype(int)  # diccionario: 1 = SÍ, 2 = NO


def construir_escenario(X: pd.DataFrame, escenario: Literal["S1", "S2", "S3"],
                        raiz: Path = RAIZ) -> pd.DataFrame:
    """S1: basales sin fuga. S2: S1 con OTRA_COMORB desagregada. S3: S1 + fuga (solo diagnóstico)."""
    base = X[["ID_REGISTRO", *BASALES_S1]].reset_index(drop=True)
    if escenario == "S1":
        return base
    if escenario == "S2":
        desag = _comorbilidades_desagregadas(base["ID_REGISTRO"], raiz)
        return pd.concat([base.drop(columns="OTRA_COMORB"), desag], axis=1)
    if escenario == "S3":
        return pd.concat([base, X[FUGA].reset_index(drop=True)], axis=1)
    raise ValueError(f"Escenario desconocido: {escenario}")


def comprimir(X_esc: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Devuelve (vectores únicos sin ID, pesos = conteo de pacientes, índice inverso fila→único)."""
    cols = [c for c in X_esc.columns if c != "ID_REGISTRO"]
    unicos, inverso, conteos = np.unique(X_esc[cols].to_numpy(), axis=0,
                                         return_inverse=True, return_counts=True)
    return pd.DataFrame(unicos, columns=cols), conteos.astype(np.int64), inverso.ravel()


def expandir(etiquetas_unicos: np.ndarray, indice_inverso: np.ndarray) -> np.ndarray:
    """Lleva etiquetas de los vectores únicos de vuelta a cada paciente."""
    return np.asarray(etiquetas_unicos)[indice_inverso]
