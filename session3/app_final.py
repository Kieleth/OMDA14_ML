# ============================================================
# app_final.py — Radar de leads de Cañadata, al final del día
# ============================================================
#
# La misma herramienta que `app.py`, después de enseñársela a
# Marta. Cambian tres cosas, una por cada pregunta suya:
#
#   1. La hoja pasa por las reglas de limpieza con las que se
#      entrenó el modelo, y la app dice qué filas deja fuera.
#   2. El modelo se examina con leads que no vio al entrenar, y
#      al lado está lo que acertaría decir siempre «no firma».
#   3. El simulador dice de cuántos leads parecidos aprendió, y avisa
#      cuando son muy pocos.
#
# Busca "CAMBIO" para ver dónde.
#
# Cómo ejecutar:
#
#   streamlit run session3/app_final.py
#
# ============================================================

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from limpieza import clean_canadata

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


# CAMBIO 1 · la hoja pasa por las mismas reglas que los datos de
# entrenamiento. Antes: `.astype(bool)` sobre texto, que convierte
# "False", "no" y "N" en verdadero.
def leer_hoja(fichero) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (leads listos para puntuar, filas que se quedan fuera)."""
    cruda = pd.read_csv(fichero)
    necesarias = COLUMNAS + ["lead_id", "company_name", "signup_date", "company_description"]
    faltan = [c for c in necesarias if c not in cruda.columns]
    if faltan:
        st.error(f"A la hoja le faltan columnas: {', '.join(faltan)}. Sin ellas no puedo puntuarla.")
        st.stop()
    limpia = clean_canadata(cruda)
    return limpia, cruda[~cruda["lead_id"].isin(limpia["lead_id"])]


def puntuar(df: pd.DataFrame) -> pd.Series:
    """Probabilidad de firmar de cada lead, según el clasificador."""
    modelo = cargar_modelo()
    X = pd.get_dummies(df[COLUMNAS], columns=["industry", "country", "source"])
    X = X.reindex(columns=modelo["feature_names"], fill_value=0).astype(float)
    return pd.Series(modelo["model"].predict_proba(X)[:, 1], index=df.index)


# CAMBIO 2 · el examen se hace con leads que el modelo no vio.
# Antes: se examinaba con los 697, y 557 de ellos se los sabía.
@st.cache_data
def leads_que_no_vio() -> pd.DataFrame:
    """Los 140 leads que el notebook apartó antes de entrenar (mismo reparto)."""
    df = pd.read_csv(NUESTROS_LEADS)
    _, apartados = train_test_split(
        df.index, test_size=0.2, random_state=42, stratify=df["converted"])
    return df.loc[apartados]


def examen(df: pd.DataFrame) -> dict:
    """Cuántos acierta el modelo en `df` y cuántos acertaría decir siempre «no firma»."""
    firmo = df["converted"]
    return {
        "Leads": len(df),
        "Acierta el modelo": int(((puntuar(df) >= 0.5) == firmo).sum()),
        "Acierta decir siempre «no firma»": int((~firmo).sum()),
    }


def firmas_por_tramo(df: pd.DataFrame) -> pd.Series:
    """Para cada tramo de probabilidad: "firmaron X de Y"."""
    tramo = pd.cut(puntuar(df) * 100, [0, 10, 30, 50, 70, 90, 101], right=False,
                   labels=["menos del 10 %", "10 a 30 %", "30 a 50 %", "50 a 70 %", "70 a 90 %", "más del 90 %"])
    cuenta = df["converted"].groupby(tramo, observed=False).agg(["sum", "size"])
    return cuenta["sum"].astype(str) + " de " + cuenta["size"].astype(str)


# CAMBIO 3 · el simulador dice de cuántos leads parecidos aprendió.
TRAMOS_HORAS = [0, 1, 2, 4, 8, 24, 48, float("inf")]
NOMBRES_TRAMOS = ["menos de 1 h", "1 a 2 h", "2 a 4 h", "4 a 8 h", "8 a 24 h", "24 a 48 h", "más de 48 h"]


@st.cache_data
def lo_que_vio_por_rapidez() -> pd.DataFrame:
    """De los leads con los que aprendió: cuántos había en cada tramo de respuesta y cuántos firmaron."""
    vistos = pd.read_csv(NUESTROS_LEADS).drop(leads_que_no_vio().index)
    tramo = pd.cut(vistos["response_time_hours"], TRAMOS_HORAS, right=False, labels=NOMBRES_TRAMOS)
    return vistos["converted"].groupby(tramo, observed=False).agg(["size", "sum"])


# ── La app ─────────────────────────────────────────────────

st.title("📡 Radar de leads")
st.caption("Cañadata · qué leads tienen más pinta de firmar")

subida = st.sidebar.file_uploader("Sube tu hoja de leads (CSV)", type="csv")
st.sidebar.caption("Si no subes nada, ves los leads de Cañadata.")

df, fuera = leer_hoja(subida if subida else NUESTROS_LEADS)
df["probabilidad"] = puntuar(df)

# CAMBIO 1 · la app dice qué ha hecho con la hoja.
if len(fuera):
    with st.expander(
        f"📥 He recibido {len(df) + len(fuera)} filas. Puntúo {len(df)} y dejo fuera {len(fuera)}.",
        expanded=True,
    ):
        st.write(
            "Estas filas tienen un dato imposible. Solo puntúo empresas de 1 a 99.999 "
            "empleados, respuestas de 0 a 720 horas, importes de 100 a 500.000 € y fechas válidas."
        )
        a_la_vista = ["lead_id", "company_name", "company_size", "response_time_hours",
                      "quoted_acv_eur", "signup_date", "demo_requested", "converted"]
        st.dataframe(fuera[[c for c in a_la_vista if c in fuera.columns]], hide_index=True)

nota = examen(leads_que_no_vio())
c1, c2, c3 = st.columns(3)
c1.metric("Leads cargados", len(df))
c2.metric("Con demo pedida", int(df["demo_requested"].sum()))
c3.metric("Acierta, en leads que no vio", f"{nota['Acierta el modelo']} de {nota['Leads']}")
c3.caption(f"Decir siempre «no firma» acierta {nota['Acierta decir siempre «no firma»']} de {nota['Leads']}.")

tab_lista, tab_lead, tab_fiar = st.tabs(["📋 A quién llamar", "🔎 Un lead", "🤝 ¿Me puedo fiar?"])

# CAMBIO 2 · el examen, a la vista. Si la hoja trae cómo acabó cada
# lead, el modelo se examina también con ella.
with tab_fiar:
    examenes = {"140 leads de Cañadata que el modelo no vio": leads_que_no_vio()}
    if subida and "converted" in df.columns and df["converted"].dtype == bool:
        examenes["Tu hoja"] = df
    st.subheader("¿Cuántos acierta?")
    st.caption("Acertar: decir «firma» (50 % o más) y que firme, o decir «no firma» y que no firme.")
    st.dataframe(pd.DataFrame({nombre: examen(d) for nombre, d in examenes.items()}).T)
    st.subheader("Cuando dice una probabilidad, ¿cuántos firmaron?")
    st.dataframe(pd.DataFrame({nombre: firmas_por_tramo(d) for nombre, d in examenes.items()}))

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
        # CAMBIO 3 · cuánto sabe el modelo de la zona a la que llevas el mando.
        visto = lo_que_vio_por_rapidez()
        tramo = pd.cut([cambio["response_time_hours"]], TRAMOS_HORAS, right=False, labels=NOMBRES_TRAMOS)[0]
        frase = (f"Respuesta en {tramo}: el modelo aprendió de {visto.loc[tramo, 'size']} leads así. "
                 f"Firmaron {visto.loc[tramo, 'sum']}.")
        if visto.loc[tramo, "size"] < 20:
            st.warning(frase + " Son muy pocos: no te fíes del número de abajo.")
        else:
            st.caption(frase)
        nueva = puntuar(pd.DataFrame([cambio])).iloc[0]
        st.metric("Con estos cambios", pct(nueva),
                  delta=f"{round(nueva * 100) - round(lead['probabilidad'] * 100):+d} puntos")
