from pathlib import Path
import io
import numpy as np
import pandas as pd

# Columnas codificadas originalmente como 1 = Si, 2 = No
COLUMNAS_BINARIAS = [
  "HABLA_LENGUA_INDIG",
  "INDIGENA",
  "HEMORRRAGICOS",
  "DIABETES",
  "HIPERTENSION",
  "ENFERMEDAD_ULC_PEPTICA",
  "INMUNOSUPR",
  "CIRROSIS_HEPATICA",
  "EMBARAZO",
  "DEFUNCION",
  "TOMA_MUESTRA",
]

# Subconjunto de comorbilidades para conteo agregado de riesgo clinico
COLUMNAS_COMORBILIDADES = [
  "DIABETES",
  "HIPERTENSION",
  "ENFERMEDAD_ULC_PEPTICA",
  "ENFERMEDAD_RENAL",
  "INMUNOSUPR",
  "CIRROSIS_HEPATICA",
]

def load_raw_data(filepath: Path) -> pd.DataFrame:
  """Carga el archivo 'dengue_abierto.csv' manejando posibles encabezados binarios o escapes y eliminando filas corruptas sin ID_REGISTRO."""
  filepath = Path(filepath)
  with open(filepath, "rb") as f:
    raw_bytes = f.read()

  # Localizar inicio real de la cabecera CSV en caso de bytes prefijados
  start_idx = raw_bytes.find(b"FECHA_ACTUALIZACION")
  if start_idx == -1:
    start_idx = raw_bytes.find(b"FECHA")

  clean_text = (
    raw_bytes[max(0, start_idx):]
    .decode("utf-8", errors="replace")
    .replace("\\_", "_")
  )

  df = pd.read_csv(io.StringIO(clean_text), low_memory=False)
  # Limpiar espacios en los nombres de las columnas
  df.columns = df.columns.str.strip()

  # Limpiar espacios en los valores de las columnas de tipo objeto
  for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].str.strip()

  # Eliminar filas sin ID_REGISTRO
  df = df[df["ID_REGISTRO"].notna()].copy()
  # Convertir ID_REGISTRO a tipo entero
  df["ID_REGISTRO"] = df["ID_REGISTRO"].astype(int)

  return df

def recode_and_clean_patients(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recodifica variables categóricas de 1/2 a 1/0, estandariza tipos de datos
    y crea variables derivadas a nivel paciente.
    """
    df_clean = df.copy()

    # 1. Recodificar variables 1 (Sí) / 2 (No) -> 1 / 0 (valores distintos a 1/2 -> NaN)
    for col in COLUMNAS_BINARIAS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].map({1: 1, 2: 0, 1.0: 1, 2.0: 0})

    # 2. Variable objetivo de Clasificación: TIPO_PACIENTE (1=Ambulatorio -> 0, 2=Hospitalizado -> 1)
    if "TIPO_PACIENTE" in df_clean.columns:
        df_clean["ES_HOSPITALIZADO"] = df_clean["TIPO_PACIENTE"].map(
            {1: 0, 2: 1, 1.0: 0, 2.0: 1}
        )

    # 3. Recodificar SEXO (Catálogo DGE: 1=Mujer, 2=Hombre) -> ES_HOMBRE (0=Mujer, 1=Hombre)
    if "SEXO" in df_clean.columns:
        df_clean["ES_HOMBRE"] = df_clean["SEXO"].map({1: 0, 2: 1, 1.0: 0, 2.0: 1})

    # 4. Asegurar tipos enteros en claves geográficas y administrativas
    int_cols = [
        "EDAD_ANOS",
        "ENTIDAD_RES",
        "MUNICIPIO_RES",
        "ENTIDAD_UM_NOTIF",
        "MUNICIPIO_UM_NOTIF",
        "INSTITUCION_UM_NOTIF",
        "DICTAMEN",
        "RESULTADO_PCR",
        "ESTATUS_CASO",
    ]
    for col in int_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").astype("Int64")

    # 5. Tratamiento de fechas y extracción de calendario epidemiológico
    df_clean["FECHA_SIGN_SINTOMAS"] = pd.to_datetime(
        df_clean["FECHA_SIGN_SINTOMAS"], errors="coerce"
    )
    iso_cal = df_clean["FECHA_SIGN_SINTOMAS"].dt.isocalendar()
    df_clean["ANIO_SINTOMAS"] = iso_cal.year.astype("Int64")
    df_clean["SEMANA_EPIDEMIOLOGICA"] = iso_cal.week.astype("Int64")
    df_clean["MES_SINTOMAS"] = df_clean["FECHA_SIGN_SINTOMAS"].dt.month.astype("Int64")

    # 6. Ingeniería de características clínicas: conteo total de comorbilidades
    existing_comorb = [c for c in COLUMNAS_COMORBILIDADES if c in df_clean.columns]
    df_clean["NUM_COMORBILIDADES"] = df_clean[existing_comorb].sum(axis=1)

    # Bandera binaria de caso confirmado por laboratorio/asociación (ESTATUS_CASO == 1)
    df_clean["ES_CONFIRMADO"] = (df_clean["ESTATUS_CASO"] == 1).astype(int)

    return df_clean


def build_weekly_entity_dataset(df_patients: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega los registros individuales por ENTIDAD_RES y SEMANA_EPIDEMIOLOGICA
    para modelado de Regresión (pronóstico de incidencia y demanda hospitalaria).
    """
    df_valid = df_patients.dropna(
        subset=["ENTIDAD_RES", "ANIO_SINTOMAS", "SEMANA_EPIDEMIOLOGICA"]
    ).copy()

    weekly = (
        df_valid.groupby(
            ["ENTIDAD_RES", "ANIO_SINTOMAS", "SEMANA_EPIDEMIOLOGICA"], as_index=False
        )
        .agg(
            TOTAL_CASOS=("ID_REGISTRO", "count"),
            CASOS_CONFIRMADOS=("ES_CONFIRMADO", "sum"),
            TOTAL_HOSPITALIZADOS=("ES_HOSPITALIZADO", "sum"),
            EDAD_PROMEDIO=("EDAD_ANOS", "mean"),
            PROP_HEMORRAGICOS=("HEMORRAGICOS", "mean"),
            PROP_DIABETES=("DIABETES", "mean"),
            PROP_HIPERTENSION=("HIPERTENSION", "mean"),
            PROM_COMORBILIDADES=("NUM_COMORBILIDADES", "mean"),
        )
        .sort_values(["ENTIDAD_RES", "ANIO_SINTOMAS", "SEMANA_EPIDEMIOLOGICA"])
    )

    # Codificación cíclica de la semana del año (52 semanas)
    weekly["SEMANA_SIN"] = np.sin(2 * np.pi * weekly["SEMANA_EPIDEMIOLOGICA"] / 52.0)
    weekly["SEMANA_COS"] = np.cos(2 * np.pi * weekly["SEMANA_EPIDEMIOLOGICA"] / 52.0)

    # Variables de rezago (lags de 1, 2 y 3 semanas) por entidad federativa
    for lag in [1, 2, 3]:
        weekly[f"CASOS_LAG_{lag}"] = weekly.groupby("ENTIDAD_RES")[
            "TOTAL_CASOS"
        ].shift(lag)
        weekly[f"HOSP_LAG_{lag}"] = weekly.groupby("ENTIDAD_RES")[
            "TOTAL_HOSPITALIZADOS"
        ].shift(lag)

    # Eliminar primeras semanas sin historial completo de rezagos para evitar NaNs en entrenamiento
    weekly_clean = weekly.dropna(subset=["CASOS_LAG_3"]).reset_index(drop=True)

    return weekly_clean


def run_preprocessing_pipeline(
    raw_filepath: str | Path = "data/raw/dengue_abierto.csv",
    output_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ejecuta el flujo completo de limpieza y guarda los dos datasets procesados
    en la carpeta destino.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data(raw_filepath)
    df_patients = recode_and_clean_patients(df_raw)
    df_weekly = build_weekly_entity_dataset(df_patients)

    patients_out = output_path / "dengue_pacientes_clean.csv"
    weekly_out = output_path / "dengue_semanal_entidad.csv"

    df_patients.to_csv(patients_out, index=False, encoding="utf-8")
    df_weekly.to_csv(weekly_out, index=False, encoding="utf-8")

    print(f"[OK] Dataset de pacientes guardado en: {patients_out} ({df_patients.shape})")
    print(f"[OK] Dataset semanal por entidad guardado en: {weekly_out} ({df_weekly.shape})")

    return df_patients, df_weekly


if __name__ == "__main__":
    run_preprocessing_pipeline()