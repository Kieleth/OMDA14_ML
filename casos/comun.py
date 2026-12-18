# ============================================================
# comun.py · Lo que comparten todos los casos
# ============================================================
#
# Carga los leads de Cañadata, los limpia con las mismas reglas
# del notebook de pre-clase y prepara la tabla para un modelo.
# No hace falta haber ejecutado nada antes: sólo lee
# `data/canadata_leads.csv`, que viene en el repositorio.
# ============================================================

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from limpieza import clean_canadata

RAIZ = Path(__file__).resolve().parent.parent

NUMERICAS = ["company_size", "emails_opened", "response_time_hours", "n_meetings", "quoted_acv_eur"]
BOOLEANAS = ["demo_requested", "decision_maker_contacted"]
CATEGORICAS = ["industry", "country", "source"]
VARIABLES = NUMERICAS + BOOLEANAS + CATEGORICAS


def leads_crudos() -> pd.DataFrame:
    """Los 728 leads tal como salen del CRM, con su desorden."""
    return pd.read_csv(RAIZ / "data" / "canadata_leads.csv")


def leads() -> pd.DataFrame:
    """Los 697 leads limpios. `converted` dice si firmaron."""
    return clean_canadata(leads_crudos())


def matriz(df: pd.DataFrame, columnas: list[str] = VARIABLES) -> pd.DataFrame:
    """Pasa las columnas elegidas a números: las categóricas, a una columna por valor."""
    categoricas = [c for c in CATEGORICAS if c in columnas]
    return pd.get_dummies(df[columnas], columns=categoricas).astype(float)


def partir(df: pd.DataFrame, semilla: int = 42):
    """80 % para entrenar, 20 % para comprobar, con la misma proporción de firmas en los dos."""
    return train_test_split(df.index, test_size=0.2, random_state=semilla, stratify=df["converted"])


def cabecera(titulo: str) -> None:
    print()
    print(titulo)
    print("=" * len(titulo))


def fila(etiqueta: str, valor, nota: str = "") -> None:
    print(f"  {etiqueta:<48}{str(valor):>9}   {nota}".rstrip())
