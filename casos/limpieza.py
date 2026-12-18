# ============================================================
# limpieza.py · Las reglas de limpieza de Cañadata
# ============================================================
#
# Es la función `clean_canadata` del notebook de pre-clase
# (`pre_class/1_classical_models.ipynb`), copiada tal cual a un
# fichero para poder usarla desde los casos.
#
# Con estas reglas se limpiaron los leads con los que se
# entrenaron los modelos del taller. Dos casos (el 10 y el 11)
# salen de mirar con calma lo que hace y lo que deja pasar.
# ============================================================

import pandas as pd


def clean_canadata(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Quita filas duplicadas (idénticas) y leads de prueba
    df = df.drop_duplicates()
    junk_patterns = ["TEST", "asdf", "DO NOT CONTACT", "XXX", "^a$", "^test$"]
    junk_mask = df["company_name"].fillna("").str.strip().str.contains(
        "|".join(junk_patterns), case=False, regex=True
    )
    df = df[~junk_mask].copy()

    # 2. Strings: trim y normaliza mayúsculas
    for col in ["industry", "country", "source"]:
        df[col] = df[col].astype("string").str.strip()

    # industry: tira a minúsculas, mapea conocidos a la forma canónica, resto → "unknown"
    canonical_industry = {"saas": "SaaS", "fintech": "fintech", "retail": "retail",
                          "logistics": "logistics", "healthcare": "healthcare"}
    df["industry"] = df["industry"].str.lower().map(canonical_industry).fillna("unknown")

    # source: tira a minúsculas, fija typos, resto → "unknown"
    canonical_source = {"organic": "organic", "paid": "paid", "referral": "referral",
                        "conference": "conference", "outbound": "outbound",
                        "conf": "conference", "paid_legacy": "paid", "outbound_v2": "outbound"}
    df["source"] = (
        df["source"].str.lower().str.replace(".", "", regex=False).str.strip()
        .map(canonical_source).fillna("unknown")
    )

    # country: tira a minúsculas, mapea aliases, resto → "unknown"
    country_map = {
        "es": "ES", "spain": "ES", "españa": "ES", "esp": "ES",
        "fr": "FR", "france": "FR", "fra": "FR",
        "de": "DE", "germany": "DE", "deutschland": "DE", "ger": "DE",
        "uk": "UK", "gb": "UK", "united kingdom": "UK", "great britain": "UK",
        "it": "IT", "italy": "IT", "italia": "IT",
        "pt": "PT", "portugal": "PT", "prt": "PT",
    }
    df["country"] = df["country"].str.lower().map(country_map).fillna("unknown")

    # 3. Booleanos a True/False reales
    truthy = {"true", "yes", "y", "1", "sí", "si"}
    def to_bool(v):
        if isinstance(v, bool): return v
        if pd.isna(v): return False
        return str(v).strip().lower() in truthy
    df["demo_requested"] = df["demo_requested"].apply(to_bool)
    df["decision_maker_contacted"] = df["decision_maker_contacted"].apply(to_bool)

    # 4. Numéricos: coerce y filtra outliers imposibles
    for col in ["company_size", "emails_opened", "response_time_hours", "quoted_acv_eur"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[(df["company_size"] > 0) & (df["company_size"] < 100_000)]
    df = df[(df["response_time_hours"].isna()) | ((df["response_time_hours"] >= 0) & (df["response_time_hours"] <= 720))]
    df = df[(df["quoted_acv_eur"].isna()) | ((df["quoted_acv_eur"] >= 100) & (df["quoted_acv_eur"] <= 500_000))]

    # 5. Fechas: parsea con format="mixed" y descarta futuras
    df["signup_date"] = pd.to_datetime(df["signup_date"].astype(str), errors="coerce", format="mixed")
    df = df[df["signup_date"].notna() & (df["signup_date"] <= pd.Timestamp("2026-06-30"))]

    # 6. Fill mínimos para no perder filas en NaN no críticas
    df["emails_opened"] = df["emails_opened"].fillna(df["emails_opened"].median())
    df["response_time_hours"] = df["response_time_hours"].fillna(df["response_time_hours"].median())
    df["quoted_acv_eur"] = df["quoted_acv_eur"].fillna(df["quoted_acv_eur"].median())
    df["company_description"] = df["company_description"].fillna("")

    return df.reset_index(drop=True)
