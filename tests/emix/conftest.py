"""Fixtures compartidas para las pruebas del agrupamiento DBSCAN."""
import pytest

from src.emix.datos import cargar_datos, excluir_inconsistencias


@pytest.fixture(scope="session")
def datos():
    return cargar_datos()


@pytest.fixture(scope="session")
def X_limpio(datos):
    return excluir_inconsistencias(datos[0])[0]


@pytest.fixture(scope="session")
def comprimido_s1(X_limpio):
    from src.emix.datos import comprimir, construir_escenario
    return comprimir(construir_escenario(X_limpio, "S1"))


@pytest.fixture(scope="session")
def U_s1(comprimido_s1):
    return comprimido_s1[0]


@pytest.fixture(scope="session")
def w_s1(comprimido_s1):
    return comprimido_s1[1]
