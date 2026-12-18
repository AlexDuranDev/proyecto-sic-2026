"""Pruebas del módulo de datos: carga, exclusiones, escenarios y compresión."""
import numpy as np
import pandas as pd
import pytest

from src.emix.datos import (
    BASALES_S1, COMORB_DESAGREGADAS, FUGA, RAIZ,
    comprimir, construir_escenario, excluir_inconsistencias, expandir,
)


def test_cargar_datos_alineados(datos):
    X, V = datos
    assert X.shape == (221395, 15) and V.shape == (221395, 8)
    assert (X.ID_REGISTRO.values == V.ID_REGISTRO.values).all()


def test_excluye_siete_embarazadas_menores_de_12(datos):
    Xf, excl = excluir_inconsistencias(datos[0])
    assert len(excl) == 7 and len(Xf) == 221388


def test_escenarios_columnas(X_limpio):
    assert list(construir_escenario(X_limpio, "S1").columns) == ["ID_REGISTRO"] + BASALES_S1
    s2 = construir_escenario(X_limpio, "S2")
    assert "OTRA_COMORB" not in s2 and set(COMORB_DESAGREGADAS) <= set(s2.columns)
    assert (s2[COMORB_DESAGREGADAS].max(axis=1).values == X_limpio.OTRA_COMORB.values).all()
    assert set(FUGA) <= set(construir_escenario(X_limpio, "S3").columns)


def test_s2_falla_si_faltan_ids(X_limpio, tmp_path):
    crudo = pd.read_csv(RAIZ / "dengue_abierto.csv", encoding="latin-1", nrows=10)
    crudo.to_csv(tmp_path / "dengue_abierto.csv", index=False, encoding="latin-1")
    with pytest.raises(ValueError, match="ID_REGISTRO"):
        construir_escenario(X_limpio, "S2", raiz=tmp_path)


def test_comprimir_y_expandir_reconstruyen(X_limpio):
    s1 = construir_escenario(X_limpio, "S1")
    U, w, inv = comprimir(s1)
    assert w.sum() == len(s1) and len(U) <= 1366
    assert (U.to_numpy()[inv] == s1[BASALES_S1].to_numpy()).all()
    assert (expandir(np.arange(len(U)), inv) == inv).all()
