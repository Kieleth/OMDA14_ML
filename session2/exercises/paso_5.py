# ============================================================
# paso_5.py — El LLM como analista: text-to-code sobre tus datos
# ============================================================
#
# En paso_4 el LLM leía una frase y opinaba. Para "¿cuál es la
# conversión por industria?" una opinión no vale: hay que CONTAR.
#
# Aquí el LLM no contesta la pregunta. ESCRIBE el código pandas que
# la contesta, y lo ejecutamos nosotros contra el DataFrame real:
#
#   pregunta en español → código Python → lo ejecutamos → resultado
#
# Es el patrón text-to-code. Dos cosas que conviene tener claras
# desde el principio:
#   - El LLM NO ve tus datos. Solo ve lo que le cuentes de ellos
#     en el prompt: los nombres de las columnas y sus valores.
#   - El resultado sale de TUS datos, no de la cabeza del LLM. Si
#     el código es correcto, el número es correcto. Por eso cada
#     respuesta trae su código: leerlo es la comprobación.
#
# ⚠ AVISO DE SEGURIDAD: léelo antes de empezar
#
# Este patrón usa `exec()` sobre código que ha escrito un LLM.
# En LOCAL, sobre un `df` que conoces, el peor caso es un error de
# pandas: lo ves en pantalla y no rompe nada.
# En PRODUCCIÓN esto no va con exec() directo. Va en un entorno
# aislado (otro proceso, con límite de tiempo), con funciones
# cerradas que el LLM solo puede elegir, o generando SQL contra una
# base de datos de solo lectura. Lo usamos aquí porque es la forma
# más corta de enseñar el patrón.
#
# ── Cómo trabajamos cada hueco ──────────────────────────────
#
#   1. PREGUNTA: la razonamos antes de tocar nada.
#   2. Rellenamos el hueco con la pista.
#   3. COMPROBACIÓN: miramos la pantalla y decidimos si tiene sentido.
#
# La app arranca aunque queden huecos. El aviso amarillo "HUECO n
# pendiente" aparece al pulsar "Preguntar", y baja de hueco en hueco.
#
# CUATRO huecos, uno por cada paso de la cadena:
#   - HUECO 1: lo que sabe el LLM (el system prompt con las columnas)
#   - HUECO 2: la llamada a la API
#   - HUECO 3: separar el código del envoltorio que trae la respuesta
#   - HUECO 4: ejecutar ese código contra `df`
#
# ── Cómo ejecutar ──────────────────────────────────────────
#
#   streamlit run session2/exercises/paso_5.py
#
# ============================================================

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Cañadata — paso 5", page_icon="🧮", layout="wide")


def _preflight() -> None:
    """Para con un mensaje claro si faltan los datos de la pre-clase."""
    csv_path = ROOT / "data" / "canadata_leads_clean.csv"
    if not csv_path.exists():
        st.error(
            f"Falta `{csv_path.relative_to(ROOT)}`. Ejecuta el notebook de pre-clase "
            f"(`pre_class/1_classical_models.ipynb`): lo genera al limpiar los datos."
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


df = load_data()
client = get_openai_client()


# ── HUECO 1 · lo que sabe el LLM ──────────────────────────
# El system prompt. Tiene que decirle al LLM:
#   - que tiene un DataFrame de pandas llamado `df`
#   - qué columnas tiene, de qué tipo y, en las categóricas, qué
#     valores toman
#   - que el código acabe guardando la respuesta en `resultado`
#   - que devuelva SOLO un bloque ```python ... ```
#
# PREGUNTA: el LLM no ha visto nunca este CSV. Si le preguntas
# "¿cuántos leads hay de Alemania?", ¿cómo va a saber que en tus
# datos Alemania se escribe `DE`? ¿Y qué devolverá el código si
# filtra por `'Alemania'`: un error o un número?
#
# Pista. Las columnas de Cañadata:
#   lead_id (str), company_name (str), industry (str ∈ {SaaS, fintech,
#   retail, logistics, healthcare, unknown}), company_size (int),
#   country (str ∈ {ES, FR, DE, UK, IT, PT, unknown}), signup_date
#   (str YYYY-MM-DD), source (str ∈ {organic, paid, referral,
#   conference, outbound}), demo_requested (bool), emails_opened
#   (float), response_time_hours (float), n_meetings (int),
#   decision_maker_contacted (bool), quoted_acv_eur (float),
#   company_description (str), converted (bool), converted_within_days
#   (float, NaN si no convirtió), lead_segment_truth (str ∈
#   {quick_mover, strategic, tire_kicker}; es la etiqueta plantada,
#   sirve para evaluar, no como dato de entrada de un modelo).
#
# Plantilla:
#   return """Eres un analista de datos. Tienes un DataFrame de pandas
#   llamado `df` con estas columnas: ...
#   Genera código Python con pandas que responda a la pregunta del usuario.
#   Termina asignando el resultado a una variable llamada `resultado`.
#   Devuelve SOLO un bloque ```python ... ```, sin explicación."""
#
# COMPROBACIÓN: pulsa un ejemplo y luego "Preguntar". Abre "👁 1 · Lo
# que sabe el LLM": tienen que estar las 17 columnas y los valores de
# `industry`, `country` y `source`. Lo que no esté ahí, para el LLM
# no existe. El aviso baja al HUECO 2. La prueba de Alemania la
# hacemos cuando funcionen los cuatro huecos.
#
# (Va dentro de una función para que la app arranque con el hueco
#  sin rellenar. El aviso salta al pulsar "Preguntar".)
# ──────────────────────────────────────────────────────────
def _build_system_prompt() -> str:
    return _hueco(1, "el system prompt, como texto, con las columnas de `df`")


@st.cache_data(show_spinner=False)
def ask_llm_for_code(_client, pregunta: str, system_prompt: str) -> tuple[str, float]:
    """Devuelve (respuesta literal del LLM, coste en € de la llamada).

    La cache guarda por (pregunta, system_prompt). Si cambias el prompt
    y repites la pregunta, se llama de nuevo y ves el efecto del cambio.
    `_client` lleva guion bajo para quedar fuera de la clave de la cache.
    """
    # ── HUECO 2 · la llamada ──────────────────────────────
    # Ahora hay DOS mensajes: el de sistema (lo que sabe y cómo debe
    # comportarse) y el del usuario (la pregunta).
    #
    # PREGUNTA: en paso_4 pusimos max_tokens=10. ¿Vale aquí ese
    # límite? ¿Qué le pasaría al código si la respuesta se corta
    # a la mitad?
    #
    # Pista:
    #   response = _client.chat.completions.create(
    #       model=MODEL,
    #       messages=[
    #           {"role": "system", "content": system_prompt},
    #           {"role": "user", "content": pregunta},
    #       ],
    #       temperature=0.0,   # misma pregunta, casi siempre mismo código
    #   )
    #
    # COMPROBACIÓN: aparece "👁 2 · Respuesta literal del LLM". Ábrela:
    # es código envuelto en una valla de tres comillas invertidas.
    # Eso todavía no se puede ejecutar. El aviso baja al HUECO 3.
    # ──────────────────────────────────────────────────────
    response = _hueco(2, "la llamada `_client.chat.completions.create(...)` con mensaje de sistema y de usuario")

    cost = (response.usage.prompt_tokens * COST_IN
            + response.usage.completion_tokens * COST_OUT) * USD_TO_EUR
    return response.choices[0].message.content, cost


# ── HUECO 3 · separar el código del envoltorio ────────────
# El LLM devuelve algo así:
#   ```python
#   resultado = df.groupby('industry')['converted'].mean()
#   ```
# Python no entiende esas tres comillas invertidas. Hay que
# quedarse SOLO con lo de dentro.
#
# PREGUNTA: le hemos pedido "SOLO un bloque de código, sin
# explicación". ¿Qué hacemos el día que no obedezca y conteste con
# una frase, o con el código sin valla?
#
# Pista:
#   m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
#   code = m.group(1) if m else text.strip()
# (si encuentra la valla, lo de dentro; si no, el texto tal cual)
#
# COMPROBACIÓN: en "3 · El código que vamos a ejecutar" ya no hay
# comillas invertidas, solo Python. Si siguen ahí, la expresión no
# ha encajado. El aviso baja al HUECO 4.
# ──────────────────────────────────────────────────────────
def extract_code(text: str) -> str:
    code = _hueco(3, "quédate con el código de dentro del bloque ```python ... ```")
    return code


# ── HUECO 4 · ejecutar el código ──────────────────────────
# `exec(code, ns)` ejecuta el texto `code` como si fuera Python.
# `ns` es un diccionario con los nombres que ese código puede usar.
# Al terminar, las variables que haya creado quedan dentro de `ns`.
#
# PREGUNTA: el código del LLM usa `df` y `pd`. ¿De dónde los saca
# si no se los damos? ¿Y por qué le pedimos en el prompt que la
# respuesta se llame siempre `resultado`?
#
# Pista (tres líneas, en lugar de la línea del _hueco):
#   ns = {"df": df, "pd": pd, "np": np}
#   exec(code, ns)
#   return ns.get("resultado", "(el código no creó `resultado`)"), None
#
# COMPROBACIÓN: pulsa "¿Cuál es la tasa de conversión por
# industria?" y "Preguntar". Salen 6 filas, entre 0,34 y 0,47.
# Lee el código: ¿hace lo que has preguntado? Después escribe
# "¿Cuántos leads hay de Alemania?". Son 88. Si sale 0, mira qué
# valor ha usado el código en el filtro y vuelve al HUECO 1.
#
# El try/except ya está puesto: un fallo del código generado se
# enseña en pantalla y no tumba la app.
# ──────────────────────────────────────────────────────────
def run_code(code: str, df: pd.DataFrame):
    try:
        _hueco(4, "tres líneas: el diccionario `ns`, `exec(code, ns)` y devolver `resultado`")
    except Exception as e:
        return None, str(e)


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


# ── App ────────────────────────────────────────────────────

st.title("🧮 Cañadata — paso 5: el LLM como analista (text-to-code)")
st.caption(f"{len(df)} leads · {len(df.columns)} columnas · modelo `{MODEL}`")

render_cost_sidebar()

with st.expander("📋 Las columnas de `df` y una muestra"):
    # .astype(str) porque el tipo de numpy no se puede pintar tal cual.
    st.dataframe(df.dtypes.astype(str).rename("tipo").to_frame(), width="stretch")
    st.dataframe(df.head(5), width="stretch")

st.subheader("Hazle una pregunta a los datos")

ejemplos = [
    "¿Cuál es la tasa de conversión por industria?",
    "¿Cuál es el ACV medio por arquetipo (lead_segment_truth)?",
    "Top 10 leads de mayor tamaño que NO convirtieron.",
    "¿Cómo varía la conversión entre los que pidieron demo y los que no?",
    "Conversiones por mes de signup.",
]

cols = st.columns(len(ejemplos))
for i, ej in enumerate(ejemplos):
    if cols[i].button(ej, key=f"ej_{i}", width="stretch"):
        st.session_state["pregunta"] = ej

pregunta = st.text_area("O escribe la tuya:", key="pregunta", height=80)

if st.button("Preguntar", type="primary", disabled=not pregunta.strip()):
    system_prompt = _build_system_prompt()                              # HUECO 1
    with st.expander("👁 1 · Lo que sabe el LLM (el system prompt)"):
        st.code(system_prompt, language=None, wrap_lines=True)

    with st.spinner("El LLM escribe el código…"):
        raw, cost = ask_llm_for_code(client, pregunta, system_prompt)   # HUECO 2
    track_cost(f"paso5:{system_prompt}:{pregunta}", cost)
    with st.expander("👁 2 · Respuesta literal del LLM"):
        st.text(raw)
    st.caption(f"Esta llamada ha costado {cost*1000:.3f} m€.")

    code = extract_code(raw)                                            # HUECO 3
    st.markdown("**3 · El código que vamos a ejecutar**")
    st.code(code, language="python")

    resultado, error = run_code(code, df)                               # HUECO 4

    if error:
        st.error(f"El código ha fallado al ejecutarse:\n\n{error}")
        st.caption(
            "El LLM solo conoce las columnas que le has contado. Mira el código: "
            "¿usa una columna o un valor que no existe? Si falta en el system "
            "prompt, añádelo y vuelve a preguntar."
        )
    else:
        st.markdown("**4 · Resultado**")
        mostrar(resultado)
        st.caption(
            "El número sale de tus datos. Que sea la respuesta a TU pregunta "
            "depende del código: léelo antes de fiarte."
        )

st.divider()
with st.expander("✅ Valores esperados"):
    st.markdown("""
- **Tasa de conversión por industria**: 6 filas (5 industrias y `unknown`), entre 0,34 y 0,47.
- **ACV medio por arquetipo**: 3 filas. `quick_mover` unos 5.100 €, `strategic` unos 19.000 €, `tire_kicker` unos 5.500 €.
- **Demo sí o no**: 0,16 sin demo y 0,52 con demo.
- **Leads de Alemania**: 88. Si sale 0, el filtro usa un valor que no está en los datos.
- **Coste**: unas décimas de m€ por pregunta. Mil preguntas, unos 20 o 30 céntimos.
""")
st.divider()
st.subheader("🚀 Si te quedas con ganas")
st.markdown(
    """
- **Preguntas de seguimiento**: guarda el historial en `st.session_state` y pásaselo al LLM en `messages`, para poder decir "¿y solo en España?".
- **Que se corrija solo**: si el código falla, vuelve a llamar al LLM con el mensaje de error y pídele que lo arregle. Dos intentos como mucho.
- **Reglas de cordura**: comprueba el resultado antes de enseñarlo. ¿Una tasa está entre 0 y 1? ¿Un recuento no supera las 697 filas? Si no, avisa.
- **Un candado**: antes de `exec()`, rechaza el código que contenga `import`, `open` u `os.`. Aquí no hace falta porque es local; en producción, sí.
- **Ejemplos en el prompt**: añade al system prompt dos o tres parejas de pregunta y código. Ayuda en las preguntas que cruzan varias columnas.
"""
)
