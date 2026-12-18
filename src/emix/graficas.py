"""Estilo común y guardado de figuras a 300 dpi en reports/figures/."""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from src.emix.datos import RAIZ

DIR_FIGURAS = RAIZ / "reports" / "figures"


def configurar_estilo() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "axes.titleweight": "bold",
                         "axes.titlesize": 12, "axes.labelsize": 10})


def guardar_figura(fig, nombre: str, directorio: Path = DIR_FIGURAS) -> Path:
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / nombre
    fig.savefig(ruta, dpi=300, bbox_inches="tight", facecolor="white")
    return ruta
