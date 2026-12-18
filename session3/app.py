# ============================================================
# app.py — Radar de leads de Cañadata, tal como salió
# ============================================================
#
# La herramienta de la sesión 3. Pone el clasificador de la
# pre-clase delante de alguien que no sabe qué es un clasificador.
#
# Se la pedimos a un LLM con tres frases:
#
#   1. "Hazme una app que cargue un CSV de leads y le ponga a
#      cada uno su probabilidad de firmar."
#   2. "Añade arriba la precisión del modelo."
#   3. "Añade un simulador: qué pasaría si cambio algo del lead."
#
# Funciona, se ve bien y no da errores. No la hemos leído.
# Hoy se la enseñamos a Marta, de Finanzas.
#
# Cómo ejecutar:
#
#   streamlit run session3/app.py
#
# ============================================================

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
NUESTROS_LEADS = ROOT / "data" / "canadata_leads_clean.csv"
CLASIFICADOR = ROOT / "session1" / "models" / "classifier.pkl"

st.set_page_config(page_title="Radar de leads · Cañadata", page_icon="📡", layout="wide")

for fichero in (NUESTROS_LEADS, CLASIFICADOR):
    if not fichero.exists():
        st.error(
            f"Falta `{fichero.relative_to(ROOT)}`. Ejecuta el notebook de pre-clase "
            f"(`pre_class/1_classical_models.ipynb`): lo genera."
        )
        st.stop()

# Lo que el clasificador mira de cada lead.
COLUMNAS = [
    "industry", "company_size", "country", "source", "demo_requested",
    "emails_opened", "response_time_hours", "n_meetings",
    "decision_maker_contacted", "quoted_acv_eur",
]


def pct(x: float) -> str:
    return f"{x * 100:.0f} %"


@st.cache_resource
def cargar_modelo() -> dict:
    return joblib.load(CLASIFICADOR)


def leer_hoja(fichero) -> pd.DataFrame:
    df = pd.read_csv(fichero)
    for col in ["demo_requested", "decision_maker_contacted"]:
        df[col] = df[col].astype(bool)
    return df


def puntuar(df: pd.DataFrame) -> pd.Series:
    """Probabilidad de firmar de cada lead, según el clasificador."""
    modelo = cargar_modelo()
    X = pd.get_dummies(df[COLUMNAS], columns=["industry", "country", "source"])
    X = X.reindex(columns=modelo["feature_names"], fill_value=0).astype(float)
    return pd.Series(modelo["model"].predict_proba(X)[:, 1], index=df.index)


def precision_del_modelo() -> float:
    df = pd.read_csv(NUESTROS_LEADS)
    return ((puntuar(df) >= 0.5) == df["converted"]).mean()


# ── La app ─────────────────────────────────────────────────

st.title("📡 Radar de leads")
st.caption("Cañadata · qué leads tienen más pinta de firmar")

subida = st.sidebar.file_uploader("Sube tu hoja de leads (CSV)", type="csv")
st.sidebar.caption("Si no subes nada, ves los leads de Cañadata.")

df = leer_hoja(subida if subida else NUESTROS_LEADS)
df["probabilidad"] = puntuar(df)

c1, c2, c3 = st.columns(3)
c1.metric("Leads cargados", len(df))
c2.metric("Con demo pedida", int(df["demo_requested"].sum()))
c3.metric("Precisión del modelo", pct(precision_del_modelo()))

tab_lista, tab_lead = st.tabs(["📋 A quién llamar", "🔎 Un lead"])

with tab_lista:
    nombres = {
        "lead_id": "Lead", "company_name": "Empresa", "industry": "Sector",
        "country": "País", "demo_requested": "Demo", "n_meetings": "Reuniones",
        "quoted_acv_eur": "Importe (€)", "probabilidad": "Probabilidad",
        "converted": "¿Firmó?",
    }
    lista = df.sort_values("probabilidad", ascending=False)
    lista = lista[[c for c in nombres if c in lista.columns]].rename(columns=nombres)
    lista["Probabilidad"] = lista["Probabilidad"] * 100
    st.dataframe(
        lista, hide_index=True,
        column_config={"Probabilidad": st.column_config.ProgressColumn(
            format="%.0f %%", min_value=0, max_value=100)},
    )
    st.download_button(
        "⬇ Descargar para Excel",
        lista.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
        "leads_puntuados.csv",
    )

with tab_lead:
    etiqueta = df["lead_id"] + " · " + df["company_name"]
    i = st.selectbox("Lead", df.index, format_func=lambda i: etiqueta[i])
    lead = df.loc[i]
    izq, der = st.columns(2)

    with izq:
        st.metric("Probabilidad de firmar", pct(lead["probabilidad"]))
        st.write(lead["company_description"])
        st.subheader("En qué se fija el modelo")
        modelo = cargar_modelo()
        pesos = pd.Series(modelo["model"].feature_importances_, index=modelo["feature_names"])
        st.bar_chart(pesos.nlargest(8), horizontal=True)

    with der:
        st.subheader("¿Y si…?")
        k = lead["lead_id"]  # cada lead guarda sus propios mandos
        horas = 0.0 if pd.isna(lead["response_time_hours"]) else float(lead["response_time_hours"])
        cambio = lead.copy()
        cambio["n_meetings"] = st.slider(
            "Reuniones", 0, max(15, int(lead["n_meetings"])), int(lead["n_meetings"]), key=f"reu_{k}")
        cambio["response_time_hours"] = st.slider(
            "Horas que tardamos en responder", 0.0, max(72.0, horas), horas, 0.1, key=f"hor_{k}")
        cambio["demo_requested"] = st.toggle("Pidió demo", bool(lead["demo_requested"]), key=f"dem_{k}")
        cambio["decision_maker_contacted"] = st.toggle(
            "Hemos hablado con quien decide", bool(lead["decision_maker_contacted"]), key=f"dec_{k}")
        nueva = puntuar(pd.DataFrame([cambio])).iloc[0]
        st.metric("Con estos cambios", pct(nueva),
                  delta=f"{round(nueva * 100) - round(lead['probabilidad'] * 100):+d} puntos")
