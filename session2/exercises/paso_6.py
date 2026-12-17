# ============================================================
# paso_6.py — El LLM como operador de tus modelos entrenados
# ============================================================
#
# En paso_5 el LLM escribe pandas sobre los datos históricos. Vale
# para "¿cuál es la conversión por industria?". Pero si la pregunta
# es "¿qué probabilidad tiene ESTE lead de convertir?", la
# respuesta no está en ninguna columna: hay que predecirla.
#
# Lo correcto no es que el LLM se invente un clasificador. Es que
# use el que entrenaste, llamando a `predict_proba`.
#
# Aquí el LLM tiene tres cosas:
#   1. el DataFrame `df`, como antes
#   2. tus cuatro modelos cargados (`classifier`, `regressor`,
#      `clusterer`, `timeseries`) y el helper `build_X`
#   3. un manual de uso: el system prompt del operador
#
# Y terminamos con la misma pregunta hecha de dos maneras, lado a
# lado: el analista (solo `df`) y el operador (`df` + modelos).
#
# ── Cómo trabajamos ─────────────────────────────────────────
#
# Primero LEEMOS el system prompt del operador, que viene escrito.
# Es el manual de las herramientas. Encima tiene tres preguntas.
#
# Después, DOS huecos, con su PREGUNTA y su COMPROBACIÓN:
#   - HUECO 1: el namespace. Qué objetos tiene de verdad a mano el
#              código del LLM cuando se ejecuta.
#   - HUECO 2: la comparación. La misma pregunta en modo analista
#              y en modo operador.
#
# La llamada a la API y la extracción del código son las de
# paso_5. Vienen ya escritas.
#
# La app arranca aunque queden huecos. El aviso amarillo "HUECO n
# pendiente" aparece al pulsar un botón.
#
# ── Cómo ejecutar ──────────────────────────────────────────
#
#   streamlit run session2/exercises/paso_6.py
#
# ============================================================

import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Cañadata — paso 6", page_icon="🧠", layout="wide")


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


# ── Marcador de huecos sin rellenar ───────────────────────
# Enseña un aviso amarillo y para la app ahí. Lo de arriba queda
# visible; lo de abajo no se pinta hasta que rellenes el hueco.
def _hueco(n: int, desc: str = ""):
    st.warning(f"👉 **HUECO {n} pendiente**: {desc}\n\nRellénalo en este archivo y recarga.")
    st.stop()


MODEL = "gpt-4.1-mini"
# Precio de gpt-4.1-mini (ene-2026): 0,40 $ por millón de tokens de
# entrada y 1,60 $ por millón de tokens de salida.
COST_IN = 0.40 / 1_000_000
COST_OUT = 1.60 / 1_000_000
USD_TO_EUR = 0.93


def track_cost(key: str, cost_eur: float) -> None:
    """Apunta el coste de una llamada. Misma clave, no se cuenta dos veces."""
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


# ── Carga ──────────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "canadata_leads_clean.csv")


@st.cache_resource
def load_classifier() -> dict:
    return joblib.load(ROOT / "session1" / "models" / "classifier.pkl")


@st.cache_resource
def load_regressor() -> dict:
    return joblib.load(ROOT / "session1" / "models" / "regressor.pkl")


@st.cache_resource
def load_clusterer() -> dict:
    return joblib.load(ROOT / "session1" / "models" / "clusterer.pkl")


@st.cache_resource
def load_timeseries() -> dict:
    return joblib.load(ROOT / "session1" / "models" / "timeseries.pkl")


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
    # Llamada casi gratis para detectar una clave mala o la red caída
    # antes del primer clic.
    try:
        client.models.list()
    except Exception as e:
        st.error(
            f"No se pudo contactar con OpenAI: `{type(e).__name__}`. "
            f"Comprueba la red y que la clave de `.env` es válida.\n\nDetalle: {e}"
        )
        st.stop()
    return client


CLF_INPUT_COLS = [
    "industry", "company_size", "country", "source", "demo_requested",
    "emails_opened", "response_time_hours", "n_meetings",
    "decision_maker_contacted", "quoted_acv_eur",
]
REG_INPUT_COLS = [c for c in CLF_INPUT_COLS if c != "quoted_acv_eur"]


def build_X(lead: dict, columns: list[str], training_features: list[str]) -> pd.DataFrame:
    """Un lead → una fila con las columnas exactas del entrenamiento. El LLM puede llamarla."""
    d = pd.DataFrame([{k: lead[k] for k in columns}])
    cat_cols = [c for c in ["industry", "country", "source"] if c in columns]
    X = pd.get_dummies(d, columns=cat_cols)
    for col in ["demo_requested", "decision_maker_contacted"]:
        if col in X.columns:
            X[col] = X[col].astype(int)
    return X.reindex(columns=training_features, fill_value=0)


@st.cache_data
def cluster_archetype_map(_df, _clusterer):
    """Para cada cluster, el arquetipo que más abunda dentro.

    Sirve para que el operador conteste "cluster 2 (strategic)" y no
    solo "2". Ojo: es el arquetipo MAYORITARIO del cluster, no una
    garantía para cada lead.
    """
    rows = []
    for _, row in _df.iterrows():
        X = build_X(row.to_dict(), REG_INPUT_COLS, _clusterer["feature_names"])
        Xs = _clusterer["scaler"].transform(X)
        rows.append({"cluster": int(_clusterer["model"].predict(Xs)[0]),
                     "archetype": row["lead_segment_truth"]})
    df_clu = pd.DataFrame(rows)
    return df_clu.groupby("cluster")["archetype"].agg(lambda s: s.mode().iloc[0]).to_dict()


df = load_data()
classifier = load_classifier()
regressor = load_regressor()
clusterer = load_clusterer()
timeseries = load_timeseries()
client = get_openai_client()
with st.spinner("Calculando a qué arquetipo se parece cada cluster (solo la primera vez)…"):
    cluster_to_archetype = cluster_archetype_map(df, clusterer)


# ── El manual del operador (YA ESCRITO: se lee, no se rellena) ────
# Es largo porque es el manual de cuatro herramientas. Léelo con
# estas tres preguntas:
#
#   1. ¿Qué le PROMETE al LLM que tiene a mano? Apunta los nombres.
#      En el HUECO 1 te toca cumplir esa promesa.
#   2. ¿Qué regla le dice cuándo usar un modelo y cuándo usar `df`?
#   3. Un lead hipotético ("una fintech de 200 empleados con 4
#      reuniones") trae 3 datos. El clasificador pide 10. ¿Quién
#      pone los otros 7, y con qué valores?
# ──────────────────────────────────────────────────────────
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


# El prompt del ANALISTA: el de paso_5. Solo conoce `df`.
SYSTEM_PROMPT_ANALISTA = (
    "Eres un analista de datos. Tienes un DataFrame de pandas llamado `df` "
    "con datos de leads B2B de Cañadata.\n\n"
    "Columnas: lead_id (str), company_name (str), industry (str ∈ {SaaS, fintech, "
    "retail, logistics, healthcare, unknown}), company_size (int), country (str ∈ "
    "{ES, FR, DE, UK, IT, PT, unknown}), source (str ∈ {organic, paid, referral, "
    "conference, outbound}), demo_requested (bool), emails_opened (float), "
    "response_time_hours (float), n_meetings (int), decision_maker_contacted "
    "(bool), quoted_acv_eur (float), company_description (str), converted (bool), "
    "lead_segment_truth (str — USA SÓLO PARA EVALUAR, no como feature).\n\n"
    "**`lead_id` es una COLUMNA, no el índice.** Para buscar un lead por id: "
    "`df[df['lead_id'] == 'L0050'].iloc[0].to_dict()`.\n\n"
    "Genera código Python pandas para responder la pregunta del usuario.\n"
    "Termina asignando el resultado a una variable llamada `resultado`.\n"
    "Devuelve SÓLO un bloque ```python ... ```, sin explicación."
)


# ── La llamada y la extracción: las de paso_5, ya escritas ─

@st.cache_data(show_spinner=False)
def ask_llm_for_code(_client, pregunta: str, system_prompt: str) -> tuple[str, float]:
    """Devuelve (respuesta literal del LLM, coste en €). Cache por (pregunta, system_prompt)."""
    response = _client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": pregunta},
        ],
        temperature=0.0,
    )
    cost = (response.usage.prompt_tokens * COST_IN
            + response.usage.completion_tokens * COST_OUT) * USD_TO_EUR
    return response.choices[0].message.content, cost


def extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return match.group(1) if match else text.strip()


def run_code(code: str, df: pd.DataFrame, mode: str):
    """Ejecuta `code` con un namespace que depende del modo.

    AQUÍ ESTÁ LA LECCIÓN DE paso_6: entre el analista y el operador
    cambian dos cosas. El prompt (lo que le DECIMOS que tiene) y el
    namespace (lo que TIENE de verdad cuando el código se ejecuta).
    """
    # ── HUECO 1 · el namespace ─────────────────────────────
    # `ns` es el diccionario con los nombres que el código del LLM
    # puede usar. En paso_5 era {"df": df, "pd": pd, "np": np}.
    #
    # PREGUNTA: el manual del operador le dice al LLM "tienes
    # `classifier`". ¿En qué línea se cumple eso? Si el código
    # generado llama a `classifier['model'].predict_proba(...)` y en
    # `ns` solo hay `df`, ¿qué pasa al ejecutarlo?
    #
    # Pista (en lugar de la línea del _hueco):
    #   ns = {"df": df, "pd": pd, "np": np}
    #   if mode == "operador":
    #       ns.update({
    #           "classifier": classifier, "regressor": regressor,
    #           "clusterer": clusterer, "timeseries": timeseries,
    #           "build_X": build_X,
    #           "CLF_INPUT_COLS": CLF_INPUT_COLS,
    #           "REG_INPUT_COLS": REG_INPUT_COLS,
    #           "cluster_to_archetype": cluster_to_archetype,
    #       })
    #
    # COMPROBACIÓN: pulsa uno a uno los cinco ejemplos y, cada vez,
    # "Preguntar (modo operador)". Cada ejemplo usa una herramienta
    # distinta: clasificador, `df`, regresor, forecast y clusterer.
    # Si alguno contesta `NameError: name '...' is not defined`, ese
    # es el nombre que falta en tu `ns`.
    # ──────────────────────────────────────────────────────
    ns = _hueco(1, "construye el diccionario `ns` según `mode` (analista u operador)")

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


def responder(pregunta: str, system_prompt: str, mode: str) -> None:
    """La cadena entera para un modo: pregunta → código → ejecución → pantalla."""
    with st.spinner(f"El LLM escribe el código (modo {mode})…"):
        raw, cost = ask_llm_for_code(client, pregunta, system_prompt)
    track_cost(f"paso6:{mode}:{hash(system_prompt)}:{pregunta}", cost)
    code = extract_code(raw)
    st.caption(f"Código generado · {cost*1000:.3f} m€")
    st.code(code, language="python")
    resultado, error = run_code(code, df, mode)
    if error:
        st.error(error)
    else:
        mostrar(resultado)


# ── App ────────────────────────────────────────────────────

st.title("🧠 Cañadata — paso 6: el LLM como operador de tus modelos")
st.caption(f"{len(df)} leads · 4 modelos entrenados · LLM `{MODEL}`")

render_cost_sidebar()

with st.expander("📖 El manual del operador (el system prompt que recibe el LLM)"):
    st.code(SYSTEM_PROMPT_OPERADOR, language=None, wrap_lines=True)

st.subheader("Hazle una pregunta")
st.caption(
    "El analista solo tiene `df`. El operador tiene `df` y los cuatro modelos. "
    "La misma pregunta puede dar dos respuestas distintas."
)

ejemplos = [
    "¿Cuál es la probabilidad de conversión del lead L0001 según el clasificador?",
    "¿Cuál es la tasa de conversión por industria?",
    "Predice el ACV de un lead fintech de 200 empleados con 4 reuniones.",
    "Forecast de conversiones para los próximos 4 meses.",
    "¿En qué cluster cae el lead L0050?",
]

cols = st.columns(len(ejemplos))
for i, ej in enumerate(ejemplos):
    if cols[i].button(ej, key=f"ej_{i}", width="stretch"):
        st.session_state["pregunta"] = ej

pregunta = st.text_area("O escribe la tuya:", key="pregunta", height=80)

col_b1, col_b2 = st.columns(2)
preguntar = col_b1.button(
    "Preguntar (modo operador)", type="primary", disabled=not pregunta.strip(), width="stretch"
)
comparar = col_b2.button("Comparar modos", disabled=not pregunta.strip(), width="stretch")

if preguntar:
    st.markdown("### 🧠 Operador (`df` + modelos)")
    responder(pregunta, SYSTEM_PROMPT_OPERADOR, "operador")

# ── HUECO 2 · la misma pregunta, dos modos ─────────────────
# `responder(pregunta, system_prompt, mode)` hace la cadena entera
# para un modo. En cada columna va una llamada.
#
# Cada modo son DOS piezas que van en pareja:
#   - el prompt: lo que le decimos al LLM que tiene
#   - el modo del namespace: lo que tiene de verdad al ejecutar
#
# PREGUNTA: "¿Cuál es la probabilidad de conversión del lead L0001
# según el clasificador?". El analista no tiene clasificador. ¿Qué
# crees que hará: decir que no puede, inventarse algo, o contestar
# a otra pregunta parecida? Apuesta antes de mirar.
#
# Pista (una línea en cada columna, en lugar de su _hueco):
#   responder(pregunta, SYSTEM_PROMPT_ANALISTA, "analista")
#   responder(pregunta, SYSTEM_PROMPT_OPERADOR, "operador")
#
# COMPROBACIÓN: pulsa el ejemplo de L0001 y "Comparar modos". Lee
# los DOS códigos antes que los resultados. Uno busca en una
# columna de `df`; el otro llama a `predict_proba`. ¿Cuál contesta
# a lo que has preguntado?
# Después cruza las piezas a propósito: en la columna del analista
# deja el modo "analista" pero pásale SYSTEM_PROMPT_OPERADOR. Sale
# un `NameError`: el código usa `build_X` y `classifier`, que en el
# namespace del analista no existen. El prompt promete herramientas
# que el namespace no entrega. Déjalo bien al acabar.
# ──────────────────────────────────────────────────────────
if comparar:
    col_an, col_op = st.columns(2)
    with col_an:
        st.markdown("### 🧮 Analista (solo `df`)")
        _hueco(2, "llama a `responder(...)` con el prompt y el modo del ANALISTA")
    with col_op:
        st.markdown("### 🧠 Operador (`df` + modelos)")
        _hueco(2, "llama a `responder(...)` con el prompt y el modo del OPERADOR")


# ── Cierre ─────────────────────────────────────────────────
st.divider()
st.info(
    "**Hoy ha sido lead a lead y pregunta a pregunta.** Has visto al LLM solo, "
    "con tus datos y con tus modelos. Mañana cerramos el taller: qué pondrías "
    "en marcha para cada tarea, y por qué."
)

st.divider()
with st.expander("✅ Valores esperados"):
    st.markdown("""
- **L0001, modo operador**: una probabilidad baja, en torno a **0,05** si tu clasificador es `xgboost` y a **0,10** si es `random_forest`. En modo analista lo habitual es `False`: no convirtió.
- **Tasa de conversión por industria**: 6 filas, entre 0,34 y 0,47. Igual en los dos modos.
- **ACV del lead fintech hipotético**: unos **9.000 €** si el LLM completa el lead con los valores por defecto del manual.
- **Forecast a 4 meses**: alrededor de 19, 13, 15 y 15 conversiones.
- **L0050**: cae en el cluster que el mapa llama `strategic`. Su arquetipo plantado es `quick_mover`.
""")
st.divider()
st.subheader("🚀 Si te quedas con ganas")
st.markdown(
    """
- **Los valores por defecto mandan**: pregunta la probabilidad de conversión de "una fintech de 200 empleados con 4 reuniones". Luego añade "con el decisor contactado y 6 reuniones". ¿Cuánto de la respuesta es tu lead y cuánto es el relleno?
- **A quién llamarías mañana**: pide los 10 leads no convertidos con mayor probabilidad según el clasificador. Lee el código: ¿recorre los leads uno a uno?
- **Tres modos**: añade a la comparación el LLM solo de paso_4.
- **Funciones cerradas**: en lugar de dejar que el LLM escriba código, dale funciones con nombre y argumentos (`predict_conversion(lead)`, `forecast(meses)`) y que solo elija cuál llamar. Es lo que se usa en producción.
- **¿Siempre lo mismo?**: haz la misma pregunta numérica tres veces con el prompt ligeramente cambiado. ¿Cambia el código? ¿Cambia el número?
"""
)
