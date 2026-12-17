# ============================================================
# dashboard_v2.py — El dashboard de la sesión 2, completo
# ============================================================
#
# Todo lo de hoy en una sola app:
#   - los cuatro paneles de ayer para un lead (clasificador,
#     regresor, cluster y forecast)
#   - 🤖 el LLM solo (paso_4): lee la descripción y pone un número
#   - 🧮 el analista (paso_5): escribe pandas sobre `df`
#   - 🧠 el operador (paso_6): escribe código que usa tus modelos
#   - la comparación: la misma pregunta en analista y en operador
#
# Es la referencia: si te atascas en un ejercicio, la solución de
# cada hueco está aquí.
#
# Cómo ejecutar:
#
#   streamlit run session2/reference_code/dashboard_v2.py
#
# ============================================================

import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Cañadata — S2", page_icon="🧠", layout="wide")


def _preflight() -> None:
    """Para con un mensaje claro si faltan los datos o los .pkl de la pre-clase."""
    csv_path = ROOT / "data" / "canadata_leads_clean.csv"
    if not csv_path.exists():
        st.error(
            f"Falta `{csv_path.relative_to(ROOT)}`. Ejecuta el notebook de pre-clase "
            f"(`pre_class/1_classical_models.ipynb`): lo genera al limpiar los datos."
        )
        st.stop()
    expected = {
        "classifier.pkl": {"model", "feature_names"},
        "regressor.pkl": {"model", "feature_names"},
        "clusterer.pkl": {"model", "scaler", "feature_names"},
        "timeseries.pkl": {"model", "history"},
    }
    models_dir = ROOT / "session1" / "models"
    for fname, expected_keys in expected.items():
        path = models_dir / fname
        if not path.exists():
            st.error(
                f"Falta `{path.relative_to(ROOT)}`. Ejecuta el notebook de pre-clase "
                f"(`pre_class/1_classical_models.ipynb`) para generarlo."
            )
            st.stop()
        try:
            obj = joblib.load(path)
        except Exception as e:
            st.error(f"No se pudo cargar `{fname}`: {e}. Vuelve a ejecutar el notebook de pre-clase.")
            st.stop()
        if not isinstance(obj, dict) or not expected_keys.issubset(obj.keys()):
            keys_found = set(obj.keys()) if isinstance(obj, dict) else type(obj).__name__
            st.error(
                f"`{fname}` no tiene la forma esperada. Esperaba las claves {expected_keys}, "
                f"encontradas: {keys_found}."
            )
            st.stop()


_preflight()


MODEL = "gpt-4.1-mini"
# Precio de gpt-4.1-mini (ene-2026): 0,40 $ por millón de tokens de
# entrada y 1,60 $ por millón de tokens de salida.
COST_IN = 0.40 / 1_000_000
COST_OUT = 1.60 / 1_000_000
USD_TO_EUR = 0.93


def eur(x: float) -> str:
    """Euros con punto de miles, a la española: 4.115 €."""
    return f"{x:,.0f}".replace(",", ".") + " €"


def track_cost(key: str, cost_eur: float) -> None:
    bag = st.session_state.setdefault("llm_call_costs", {})
    bag[key] = cost_eur


def render_cost_sidebar() -> None:
    bag = st.session_state.get("llm_call_costs", {})
    if not bag:
        return
    total = sum(bag.values())
    with st.sidebar:
        st.divider()
        st.metric("💰 Coste LLM", f"{total*1000:.2f} m€", f"{len(bag)} llamadas distintas")
        st.caption("m€ = milésimas de euro. 1.000 m€ = 1 €.")


def coste(response) -> float:
    return (response.usage.prompt_tokens * COST_IN
            + response.usage.completion_tokens * COST_OUT) * USD_TO_EUR


# ── Carga ──────────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "canadata_leads_clean.csv")


@st.cache_resource
def load_model(name: str) -> dict:
    return joblib.load(ROOT / "session1" / "models" / f"{name}.pkl")


@st.cache_resource
def get_openai_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        st.error(
            "No encuentro OPENAI_API_KEY. Crea el archivo `.env` en la raíz del "
            "proyecto con una línea: `OPENAI_API_KEY=sk-...`"
        )
        st.stop()
    client = OpenAI(api_key=api_key, timeout=10.0)
    try:
        client.models.list()
    except Exception as e:
        st.error(
            f"No se pudo contactar con OpenAI: `{type(e).__name__}`. "
            f"Comprueba la red y que la clave de `.env` es válida.\n\nDetalle: {e}"
        )
        st.stop()
    return client


# ── Helpers ────────────────────────────────────────────────

CLF_INPUT_COLS = [
    "industry", "company_size", "country", "source", "demo_requested",
    "emails_opened", "response_time_hours", "n_meetings",
    "decision_maker_contacted", "quoted_acv_eur",
]
REG_INPUT_COLS = [c for c in CLF_INPUT_COLS if c != "quoted_acv_eur"]


def build_X(lead: dict, columns: list[str], training_features: list[str]) -> pd.DataFrame:
    """Un lead → una fila con las columnas exactas del entrenamiento."""
    d = pd.DataFrame([{k: lead[k] for k in columns}])
    cat_cols = [c for c in ["industry", "country", "source"] if c in columns]
    X = pd.get_dummies(d, columns=cat_cols)
    for col in ["demo_requested", "decision_maker_contacted"]:
        if col in X.columns:
            X[col] = X[col].astype(int)
    return X.reindex(columns=training_features, fill_value=0)


@st.cache_data
def cluster_archetype_map(_df, _clusterer):
    """Para cada cluster, el arquetipo que más abunda dentro."""
    rows = []
    for _, row in _df.iterrows():
        X = build_X(row.to_dict(), REG_INPUT_COLS, _clusterer["feature_names"])
        Xs = _clusterer["scaler"].transform(X)
        rows.append({"cluster": int(_clusterer["model"].predict(Xs)[0]),
                     "archetype": row["lead_segment_truth"]})
    df_clu = pd.DataFrame(rows)
    return df_clu.groupby("cluster")["archetype"].agg(lambda s: s.mode().iloc[0]).to_dict()


# ── paso_4: el LLM solo ────────────────────────────────────

def build_scoring_prompt(description: str) -> str:
    return f"""Eres un analista comercial B2B en Cañadata, una SaaS
de gestión de pipeline. Lee la descripción y estima la
probabilidad (0-100) de que esta empresa se convierta en cliente.
Devuelve SOLO el número entero, sin explicación.

Descripción: {description}"""


@st.cache_data(show_spinner=False)
def ask_llm_for_score(_client, prompt: str) -> tuple[str, float]:
    response = _client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip(), coste(response)


def parse_score(text: str) -> int:
    m = re.search(r"\d+", text)
    return int(m.group(0)) if m else -1


# ── paso_5 y paso_6: analista y operador ───────────────────

SYSTEM_PROMPT_ANALISTA = """Eres un analista de datos. Tienes un DataFrame de pandas llamado `df` con datos de leads B2B (Cañadata).

Columnas: lead_id (str), company_name (str), industry (str ∈ {SaaS, fintech, retail, logistics, healthcare, unknown}), company_size (int), country (str ∈ {ES, FR, DE, UK, IT, PT, unknown}), signup_date (str YYYY-MM-DD), source (str ∈ {organic, paid, referral, conference, outbound}), demo_requested (bool), emails_opened (float), response_time_hours (float), n_meetings (int), decision_maker_contacted (bool), quoted_acv_eur (float), company_description (str), converted (bool), converted_within_days (float, NaN si no convirtió), lead_segment_truth (str ∈ {quick_mover, strategic, tire_kicker}, USA SÓLO PARA EVALUAR, no como feature de modelos supervisados).

**`lead_id` es una COLUMNA, no el índice.** Para buscar un lead por id: `df[df['lead_id'] == 'L0050'].iloc[0].to_dict()`.

Genera código Python pandas para responder la pregunta del usuario.
Termina asignando el resultado a una variable llamada `resultado`.
Devuelve SÓLO un bloque ```python ... ```, sin explicación."""


SYSTEM_PROMPT_OPERADOR = """Eres un asistente con acceso a:
  - `df`: DataFrame de leads de Cañadata. **`lead_id` es una COLUMNA, no el índice.** Para buscar un lead por id, usa: `df[df['lead_id'] == 'L0050'].iloc[0].to_dict()`.
  - Columnas de df: lead_id, company_name, industry, company_size, country, source, signup_date, demo_requested, emails_opened, response_time_hours, n_meetings, decision_maker_contacted, quoted_acv_eur, company_description, converted, converted_within_days, lead_segment_truth.

  - `classifier` (dict con 'model', 'feature_names'). Para predecir conversión sobre 1 lead:
        X = build_X(lead_dict, CLF_INPUT_COLS, classifier['feature_names'])
        proba = classifier['model'].predict_proba(X)[0, 1]
  - `regressor` (target en log space; convierte con np.exp):
        X = build_X(lead_dict, REG_INPUT_COLS, regressor['feature_names'])
        acv = float(np.exp(regressor['model'].predict(X))[0])
  - `clusterer` (dict con 'model', 'scaler', 'feature_names'). Para 1 lead:
        Xs = clusterer['scaler'].transform(build_X(lead_dict, REG_INPUT_COLS, clusterer['feature_names']))
        cluster_id = clusterer['model'].predict(Xs)[0]
  - `timeseries` (dict con 'model' (Prophet entrenado), 'history' (Series mensual)). Para forecast:
        future = timeseries['model'].make_future_dataframe(periods=N, freq='MS')
        fc = timeseries['model'].predict(future)
        forecast = fc.set_index('ds')['yhat'].iloc[-N:]
  - `build_X(lead_dict, columns, training_features)` helper.
  - `CLF_INPUT_COLS`, `REG_INPUT_COLS` constantes.
  - `cluster_to_archetype`: dict {cluster_id: archetype}. Tras predecir cluster, mapea con:
        archetype = cluster_to_archetype.get(cluster_id, "?")
    Para que la respuesta sea 'cluster 2 (strategic)' en vez de solo '2'.

**IMPORTANTE — construcción de leads hipotéticos**:
Si el usuario describe un lead hipotético sin todas las features, RELLENA LOS HUECOS con estos defaults razonables:
    DEFAULTS = {
        'industry': 'SaaS', 'company_size': 100, 'country': 'ES', 'source': 'organic',
        'demo_requested': False, 'emails_opened': 5, 'response_time_hours': 24,
        'n_meetings': 1, 'decision_maker_contacted': False, 'quoted_acv_eur': 5000.0
    }
    lead = {**DEFAULTS, **lo_que_el_usuario_dijo}

Reglas:
  - Para "¿qué probabilidad tiene este lead?" usa el clasificador.
  - Para "¿tasa de conversión por X en df?" usa df.
  - Para predicción de ACV individual: regressor con np.exp.
  - Para forecast temporal: timeseries con Prophet.
  - Para cluster: clusterer con scaler.
  - Termina con `resultado = ...`. Devuelve SÓLO ```python ... ```."""

PROMPTS = {"analista": SYSTEM_PROMPT_ANALISTA, "operador": SYSTEM_PROMPT_OPERADOR}


@st.cache_data(show_spinner=False)
def ask_llm_for_code(_client, pregunta: str, system_prompt: str) -> tuple[str, float]:
    response = _client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": pregunta},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content, coste(response)


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text.strip()


def run_code(code: str, df: pd.DataFrame, mode: str):
    ns = {"df": df, "pd": pd, "np": np}
    if mode == "operador":
        ns.update({
            "classifier": classifier, "regressor": regressor,
            "clusterer": clusterer, "timeseries": timeseries,
            "build_X": build_X,
            "CLF_INPUT_COLS": CLF_INPUT_COLS,
            "REG_INPUT_COLS": REG_INPUT_COLS,
            "cluster_to_archetype": cluster_to_archetype,
        })
    try:
        exec(code, ns)
        return ns.get("resultado", "(el código no creó `resultado`)"), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def mostrar(resultado) -> None:
    """Pinta el resultado: tabla si es una tabla, número grande si es un valor suelto."""
    if isinstance(resultado, pd.DataFrame):
        st.dataframe(resultado, width="stretch")
    elif isinstance(resultado, pd.Series):
        st.dataframe(resultado.to_frame("valor"), width="stretch")
    elif isinstance(resultado, (float, np.floating)):
        st.metric("Resultado", f"{resultado:.4f}")
    elif isinstance(resultado, (bool, int, np.generic)) or (isinstance(resultado, str) and len(resultado) <= 40):
        st.metric("Resultado", str(resultado))
    else:
        st.write(resultado)


def responder(pregunta: str, mode: str) -> None:
    """La cadena entera para un modo: pregunta → código → ejecución → pantalla."""
    with st.spinner(f"El LLM escribe el código (modo {mode})…"):
        raw, cost = ask_llm_for_code(client, pregunta, PROMPTS[mode])
    track_cost(f"v2:{mode}:{pregunta}", cost)
    code = extract_code(raw)
    st.caption(f"Código generado · {cost*1000:.3f} m€")
    st.code(code, language="python")
    resultado, error = run_code(code, df, mode)
    if error:
        st.error(error)
    else:
        mostrar(resultado)


# ── Cargas ─────────────────────────────────────────────────

df = load_data()
classifier = load_model("classifier")
regressor = load_model("regressor")
clusterer = load_model("clusterer")
timeseries = load_model("timeseries")
client = get_openai_client()
with st.spinner("Calculando a qué arquetipo se parece cada cluster (solo la primera vez)…"):
    cluster_to_archetype = cluster_archetype_map(df, clusterer)


# ── App ────────────────────────────────────────────────────

st.title("🧠 Cañadata — Dashboard S2")
st.caption(f"{len(df)} leads · 4 modelos entrenados · 3 modos de LLM (`{MODEL}`)")

with st.sidebar:
    st.subheader("Lead")
    lead_id = st.selectbox("lead_id", df["lead_id"].tolist())
    st.divider()
    st.subheader("Forecast")
    forecast_months = st.slider("Meses", 1, 12, 6)

render_cost_sidebar()

lead = df[df["lead_id"] == lead_id].iloc[0].to_dict()

st.subheader("Datos del lead")
visible = ["company_name", "industry", "company_size", "country", "source",
           "demo_requested", "emails_opened", "response_time_hours",
           "n_meetings", "decision_maker_contacted", "quoted_acv_eur"]
st.json({k: lead[k] for k in visible}, expanded=False)
desc = lead.get("company_description")
tiene_descripcion = isinstance(desc, str) and desc.strip() != ""
st.info(f"_{desc}_" if tiene_descripcion else "(este lead no tiene descripción)")

# Los tres de ayer y el LLM solo
col_clf, col_reg, col_clu, col_llm = st.columns(4)

with col_clf:
    st.subheader("🎯 Clasificador")
    X_clf = build_X(lead, CLF_INPUT_COLS, classifier["feature_names"])
    proba_clf = classifier["model"].predict_proba(X_clf)[0, 1]
    st.metric("P(convertir)", f"{proba_clf:.1%}")
    st.caption("✓ convirtió" if lead["converted"] else "✗ no convirtió")

with col_reg:
    st.subheader("💰 Regresor")
    X_reg = build_X(lead, REG_INPUT_COLS, regressor["feature_names"])
    acv_pred = float(np.exp(regressor["model"].predict(X_reg))[0])
    st.metric("ACV predicho", eur(acv_pred))
    st.caption(f"cotizado: {eur(lead['quoted_acv_eur'])}")

with col_clu:
    st.subheader("🔮 Cluster")
    X_clu = build_X(lead, REG_INPUT_COLS, clusterer["feature_names"])
    cluster_id = int(clusterer["model"].predict(clusterer["scaler"].transform(X_clu))[0])
    st.metric("Cluster", f"#{cluster_id} · {cluster_to_archetype.get(cluster_id, '?')}")
    st.caption(f"plantado: `{lead['lead_segment_truth']}`")

with col_llm:
    st.subheader("🤖 LLM solo")
    if tiene_descripcion:
        prompt = build_scoring_prompt(desc)
        with st.spinner("Pregunto al LLM…"):
            respuesta, cost_zs = ask_llm_for_score(client, prompt)
        track_cost(f"v2:score:{prompt}", cost_zs)
        score = parse_score(respuesta)
        st.metric("P(convertir)", f"{score}%" if score >= 0 else "n/d")
        st.caption("Solo lee la descripción.")
    else:
        st.warning("Sin descripción, el LLM no tiene nada que leer.")

# Forecast (de ayer)
st.divider()
st.subheader("📈 Histórico y forecast")
history = timeseries["history"]
future = timeseries["model"].make_future_dataframe(periods=forecast_months, freq="MS")
fc = timeseries["model"].predict(future).set_index("ds").iloc[-forecast_months:]

fig = go.Figure()
fig.add_trace(go.Scatter(x=history.index, y=history.values, name="histórico", line=dict(color="steelblue")))
fig.add_trace(go.Scatter(x=fc.index, y=fc["yhat"], name="forecast", line=dict(color="darkorange")))
fig.add_trace(go.Scatter(
    x=list(fc.index) + list(fc.index[::-1]),
    y=list(fc["yhat_upper"]) + list(fc["yhat_lower"][::-1]),
    fill="toself", fillcolor="rgba(255,165,0,0.15)",
    line=dict(color="rgba(0,0,0,0)"),
    name="banda 80%",
))
fig.update_layout(height=280, margin=dict(l=0, r=0, t=20, b=0))
st.plotly_chart(fig, width="stretch")

# Pregunta en lenguaje natural, con el modo a elegir
st.divider()
st.subheader("💬 Pregunta en lenguaje natural")
st.caption("El analista solo tiene `df`. El operador tiene `df` y los cuatro modelos.")

col_mode, col_q = st.columns([1, 4])
with col_mode:
    modo = st.radio("Modo", ["analista", "operador"], index=1)
with col_q:
    pregunta = st.text_area(
        "Pregunta:", height=80,
        placeholder="Por ejemplo: predice el ACV de un lead fintech de 200 empleados con 4 reuniones",
    )

col_b1, col_b2 = st.columns(2)
preguntar = col_b1.button("Preguntar", type="primary", disabled=not pregunta.strip(), width="stretch")
comparar = col_b2.button("Comparar modos", disabled=not pregunta.strip(), width="stretch")

if preguntar:
    responder(pregunta, modo)

if comparar:
    col_an, col_op = st.columns(2)
    with col_an:
        st.markdown("### 🧮 Analista (solo `df`)")
        responder(pregunta, "analista")
    with col_op:
        st.markdown("### 🧠 Operador (`df` + modelos)")
        responder(pregunta, "operador")
