# ============================================================
# paso_4.py — El LLM solo: puntuar un lead leyendo una frase
# ============================================================
#
# Ayer serviste cuatro modelos entrenados. Hoy entra el LLM, en
# tres niveles. Este es el primero: SIN herramientas.
#
# El LLM solo ve la descripción libre del lead (`company_description`,
# la nota que dejó el comercial) y le pedimos un número de 0 a 100.
# No ve las columnas del CRM, no ve el DataFrame, no ve tus modelos.
#
# Al lado ponemos el clasificador de ayer, que ve 10 columnas del
# CRM y NO lee la descripción. Dos lectores, dos fuentes distintas,
# el mismo lead. La pregunta del ejercicio: ¿qué sabe cada uno que
# el otro no sabe?
#
# ── Cómo trabajamos cada hueco ──────────────────────────────
#
#   1. PREGUNTA: la leemos y la razonamos antes de tocar nada.
#   2. Rellenamos el hueco con la pista.
#   3. COMPROBACIÓN: miramos la pantalla y decidimos si tiene
#      sentido. Algunos huecos, mal rellenados, no dan error.
#
# Hoy los huecos están marcados con `_hueco(n, ...)`. Mientras
# quede uno sin rellenar, la app enseña un aviso amarillo
# "HUECO n pendiente" y se para ahí. No es un error: te dice por
# dónde vas. Al rellenarlo, el aviso baja al siguiente.
#
# TRES huecos:
#   - HUECO 1: el prompt (rol + tarea + formato)
#   - HUECO 2: la llamada a la API
#   - HUECO 3: pasar del texto de la respuesta a un número
#
# ── Cómo ejecutar ──────────────────────────────────────────
#
#   streamlit run session2/exercises/paso_4.py
#
# Necesitas `.env` en la raíz con tu OPENAI_API_KEY. Lo comprueba
# `python setup_check.py`.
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
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Cañadata — paso 4", page_icon="🤖", layout="wide")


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


def eur(x: float) -> str:
    """Euros con punto de miles, a la española: 4.115 €."""
    return f"{x:,.0f}".replace(",", ".") + " €"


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


# ── Carga (como ayer, todo en cache) ──────────────────────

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


@st.cache_data
def leads_nuevos(df: pd.DataFrame) -> set:
    """Los leads que el clasificador NO vio al entrenar.

    El notebook de pre-clase apartó un 20 % de los leads para examinar
    al clasificador. Aquí repetimos el mismo corte, con la misma
    semilla, para saber cuáles son. Con el resto jugaría con ventaja:
    se los estudió con la respuesta delante.
    """
    _, idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42, stratify=df["converted"]
    )
    return set(df["lead_id"].iloc[idx])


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


# ── Helpers (los de ayer) ──────────────────────────────────

CLF_INPUT_COLS = [
    "industry", "company_size", "country", "source", "demo_requested",
    "emails_opened", "response_time_hours", "n_meetings",
    "decision_maker_contacted", "quoted_acv_eur",
]
REG_INPUT_COLS = [c for c in CLF_INPUT_COLS if c != "quoted_acv_eur"]


def build_X(lead: dict, columns: list[str], training_features: list[str]) -> pd.DataFrame:
    """Un lead → una fila con las columnas exactas del entrenamiento."""
    df = pd.DataFrame([{k: lead[k] for k in columns}])
    cat_cols = [c for c in ["industry", "country", "source"] if c in columns]
    X = pd.get_dummies(df, columns=cat_cols)
    for col in ["demo_requested", "decision_maker_contacted"]:
        if col in X.columns:
            X[col] = X[col].astype(int)
    return X.reindex(columns=training_features, fill_value=0)


# ── El LLM solo: lo NUEVO ──────────────────────────────────

MODEL = "gpt-4.1-mini"
# Precio de gpt-4.1-mini (ene-2026): 0,40 $ por millón de tokens de
# entrada y 1,60 $ por millón de tokens de salida.
COST_PER_INPUT_TOKEN_USD = 0.40 / 1_000_000
COST_PER_OUTPUT_TOKEN_USD = 1.60 / 1_000_000
USD_TO_EUR = 0.93


# ── HUECO 1 · el prompt ────────────────────────────────────
# El prompt es TODO lo que el LLM va a saber del lead. Tres partes:
#   - rol:     quién es (un analista comercial B2B de Cañadata)
#   - tarea:   qué estima (la probabilidad, de 0 a 100, de que la
#              empresa de la descripción acabe siendo cliente)
#   - formato: qué devuelve (SOLO el número entero, sin explicación)
#
# PREGUNTA: lee la descripción del lead que tienes en pantalla.
# Solo con esa frase, ¿qué número le pondrías tú de 0 a 100?
# Apúntalo. ¿Qué dato echas de menos para decidir?
#
# Pista (un f-string: fíjate en la `f` de delante de las comillas):
#   return f"""Eres un analista comercial B2B en Cañadata, una SaaS
#   de gestión de pipeline. Lee la descripción y estima la
#   probabilidad (0-100) de que esta empresa se convierta en cliente.
#   Devuelve SOLO el número entero, sin explicación.
#
#   Descripción: {description}"""
#
# COMPROBACIÓN: recarga y abre "👁 El prompt, tal cual sale", en la
# columna del LLM. Tiene que verse la frase del lead. Si ves
# `{description}` con sus llaves, falta la `f`: no da error, el LLM
# puntuaría sin haber leído nada. El aviso baja al HUECO 2.
# ──────────────────────────────────────────────────────────
def build_scoring_prompt(description: str) -> str:
    return _hueco(1, "construye el f-string del prompt (rol + tarea + formato)")


@st.cache_data(show_spinner=False)
def ask_llm_for_score(_client, prompt: str) -> tuple[str, float]:
    """Devuelve (respuesta literal del LLM, coste en € de la llamada).

    La cache guarda por `prompt`: mismo prompt, no se vuelve a pagar.
    Si cambias el prompt, se llama de nuevo. `_client` lleva guion
    bajo para que Streamlit no intente meterlo en la clave de la cache.
    """
    # ── HUECO 2 · la llamada ──────────────────────────────
    # PREGUNTA: pedimos un número de 0 a 100. ¿Cuántos tokens de
    # respuesta hacen falta? Y si mañana preguntas otra vez por el
    # mismo lead, ¿quieres el mismo número o te vale uno distinto?
    #
    # Pista:
    #   response = _client.chat.completions.create(
    #       model=MODEL,
    #       messages=[{"role": "user", "content": prompt}],
    #       max_tokens=10,      # un número cabe de sobra; corta si divaga
    #       temperature=0.0,    # mismo prompt, casi siempre misma respuesta
    #   )
    #
    # COMPROBACIÓN: bajo el prompt aparece "Respuesta literal del
    # LLM" con un número y lo que ha costado. Cambia de lead y vuelve
    # al anterior: sale al instante y el coste del panel lateral no
    # sube (es la cache). El aviso baja al HUECO 3.
    # ──────────────────────────────────────────────────────
    response = _hueco(2, "la llamada `_client.chat.completions.create(...)` con max_tokens=10 y temperature=0")

    text = response.choices[0].message.content.strip()
    cost_eur = (
        response.usage.prompt_tokens * COST_PER_INPUT_TOKEN_USD
        + response.usage.completion_tokens * COST_PER_OUTPUT_TOKEN_USD
    ) * USD_TO_EUR
    return text, cost_eur


# ── HUECO 3 · del texto al número ─────────────────────────
# La respuesta del LLM es TEXTO: "73", "73%", "Probabilidad: 73".
# Para ponerla al lado del clasificador necesitamos un entero.
#
# PREGUNTA: si el LLM contestara "0.7", ¿qué número sacaría una
# expresión que busca "la primera tira de dígitos"? ¿Y con "Entre
# 60 y 70"? ¿De quién sería la culpa: del parser o del prompt?
#
# Pista: re.search(r"\d+", text) encuentra la primera tira de
# dígitos, .group(0) la devuelve como texto e int(...) la convierte.
# Si no hay ningún dígito, devolvemos -1.
#   m = re.search(r"\d+", text)
#   return int(m.group(0)) if m else -1
#
# COMPROBACIÓN: la métrica "P(convertir)" del LLM tiene que decir
# lo mismo que la "Respuesta literal" de encima. Si no coinciden,
# el fallo está aquí. Abajo aparecen "Lado a lado" y el marcador.
# ──────────────────────────────────────────────────────────
def parse_score(text: str) -> int:
    return _hueco(3, "saca el primer número entero del texto con re.search")


# ── Cargas ─────────────────────────────────────────────────

df = load_data()
classifier = load_classifier()
regressor = load_regressor()
clusterer = load_clusterer()
client = get_openai_client()
nuevos = leads_nuevos(df)


# ── App ────────────────────────────────────────────────────

st.title("🤖 Cañadata — paso 4: el clasificador de ayer y el LLM solo")
st.caption(f"{len(df)} leads · clasificador `{classifier['kind']}` · LLM `{MODEL}`")

with st.sidebar:
    st.subheader("Selecciona un lead")
    solo_nuevos = st.checkbox(
        f"Solo los {len(nuevos)} leads que el clasificador no vio al entrenar",
        value=True,
        help=(
            "El notebook de pre-clase apartó un 20 % de los leads para examinar "
            "al clasificador. Con los demás juega con ventaja: se los estudió "
            "con la respuesta delante."
        ),
    )
    lead_id = st.selectbox(
        "lead_id", [i for i in df["lead_id"] if not solo_nuevos or i in nuevos]
    )

render_cost_sidebar()

lead = df[df["lead_id"] == lead_id].iloc[0].to_dict()

# La descripción, primero: es lo único que verá el LLM
st.subheader("Descripción de la empresa (lo único que verá el LLM)")
desc = lead.get("company_description")
tiene_descripcion = isinstance(desc, str) and desc.strip() != ""
st.info(f"_{desc}_" if tiene_descripcion else "(este lead no tiene descripción)")

# Cuatro paneles: los tres de ayer y el LLM
col_clf, col_reg, col_clu, col_llm = st.columns(4)

with col_clf:
    st.subheader("🎯 Clasificador")
    X_clf = build_X(lead, CLF_INPUT_COLS, classifier["feature_names"])
    proba_clf = classifier["model"].predict_proba(X_clf)[0, 1]
    st.metric("P(convertir)", f"{proba_clf:.1%}")
    st.caption("Ve 10 columnas del CRM. No lee la descripción.")

with col_reg:
    st.subheader("💰 Regresión")
    X_reg = build_X(lead, REG_INPUT_COLS, regressor["feature_names"])
    acv_pred = float(np.exp(regressor["model"].predict(X_reg))[0])
    st.metric("ACV predicho", eur(acv_pred))

with col_clu:
    st.subheader("🔮 Cluster")
    X_clu = build_X(lead, REG_INPUT_COLS, clusterer["feature_names"])
    cluster_id = int(clusterer["model"].predict(clusterer["scaler"].transform(X_clu))[0])
    st.metric("Cluster", f"#{cluster_id}")

with col_llm:
    st.subheader("🤖 LLM solo")
    score = None
    if not tiene_descripcion:
        st.warning("Sin descripción, el LLM no tiene nada que leer.")
    else:
        prompt = build_scoring_prompt(desc)                           # HUECO 1
        with st.expander("👁 El prompt, tal cual sale"):
            st.write(prompt)
        with st.spinner("Pregunto al LLM…"):
            respuesta, cost_llm = ask_llm_for_score(client, prompt)   # HUECO 2
        track_cost(f"paso4:{prompt}", cost_llm)
        st.caption(
            f"Respuesta literal del LLM: `{respuesta}` · "
            f"coste {cost_llm*1000:.3f} m€"
        )
        score = parse_score(respuesta)                                # HUECO 3
        if score < 0:
            st.error("No hay ningún número en la respuesta. Mira el prompt y el HUECO 3.")
            score = None
        else:
            st.metric("P(convertir)", f"{score}%")
            st.caption("Lee una frase. No ve el CRM.")

# Los dos lectores y lo que pasó
st.divider()
st.subheader("🪞 Lado a lado")
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Clasificador (10 columnas)", f"{proba_clf:.0%}")
col_b.metric("LLM (una frase)", f"{score}%" if score is not None else "n/d")
col_c.metric("Qué pasó", "✓ convirtió" if lead["converted"] else "✗ no convirtió")
col_d.metric("Arquetipo plantado", lead["lead_segment_truth"])
st.caption(
    "El clasificador ve las columnas del CRM y no lee la descripción. El LLM lee "
    "la descripción y no ve el CRM. Cambia de lead y fíjate en cuándo coinciden, "
    "cuándo discrepan y quién se acerca más a lo que pasó."
)

# Marcador: los leads que llevas mirados en esta sesión
if score is not None:
    st.session_state.setdefault("marcador", {})[lead_id] = {
        "arquetipo": lead["lead_segment_truth"],
        "clasificador": round(proba_clf * 100),
        "LLM": score,
        "convirtió": bool(lead["converted"]),
        "nuevo para el clasificador": lead_id in nuevos,
    }
marcador = pd.DataFrame.from_dict(st.session_state.get("marcador", {}), orient="index")
if len(marcador):
    st.subheader("📋 Marcador")

    def aciertos(col: str) -> int:
        return int(((marcador[col] >= 50) == marcador["convirtió"]).sum())

    st.caption(
        f"Leads mirados: {len(marcador)}. Con el corte en 50, el clasificador acierta "
        f"{aciertos('clasificador')} y el LLM acierta {aciertos('LLM')}."
    )
    st.dataframe(marcador, width="stretch")

st.divider()
with st.expander("✅ Valores esperados"):
    st.markdown("""
- **Primer lead del desplegable** (L0500, con la casilla de "leads nuevos" marcada): el clasificador da en torno al **63 %** si el tuyo es `xgboost` y al **55 %** si es `random_forest`. Convirtió.
- **El LLM** devuelve un entero de 0 a 100. Con `temperature=0`, volver a preguntar por el mismo lead da el mismo número.
- **Coste**: unas 0,04 m€ por llamada. Mil leads, unos 4 céntimos.
""")
st.divider()
st.subheader("🚀 Si te quedas con ganas")
st.markdown(
    """
- **Un lead sin nota**: busca `L0379`. Su descripción es "(no notes)". ¿Qué número le pone el LLM? ¿Debería ponerle alguno? Cambia el prompt para que devuelva -1 cuando la descripción no diga nada.
- **Un prompt desconfiado**: añade "No te fíes del lenguaje comercial: si no hay señales de presupuesto o de urgencia, puntúa bajo". ¿Cambian los números? ¿Mejora tu marcador?
- **Dale la tasa base**: dile al LLM que, de media, convierte el 39 % de los leads. ¿Se mueven sus respuestas hacia ese número?
- **Que diga cuánto se fía**: pídele además su confianza ("alta", "media" o "baja"). Tendrás que subir `max_tokens` y ampliar el parser.
- **En lote**: puntúa los 140 leads nuevos de una vez y cuenta los aciertos de cada lector. Son 140 llamadas: menos de un céntimo.
"""
)
