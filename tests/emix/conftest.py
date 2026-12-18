"""Fixtures compartidas para las pruebas del agrupamiento DBSCAN."""
import pytest

from src.emix.datos import cargar_datos, excluir_inconsistencias


@pytest.fixture(scope="session")
def datos():
    return cargar_datos()


@pytest.fixture(scope="session")
def X_limpio(datos):
    return excluir_inconsistencias(datos[0])[0]
