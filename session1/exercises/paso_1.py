# ============================================================
# paso_1.py — Primera herramienta: el clasificador, servido
# ============================================================
#
# ── Marco del taller ───────────────────────────────────────
#
# Este taller va sobre LLM con herramientas. El LLM es el
# protagonista, pero un LLM solo alucina números. Para hacer
# ML de verdad, el LLM necesita HERRAMIENTAS que sabe cuándo
# usar. Hoy construimos esas herramientas. Tú las usas a mano
# primero — para saber qué entran y qué sacan. Mañana se las
# damos al LLM.
#
# ── Qué construyes ─────────────────────────────────────────
#
# La primera herramienta: una interfaz Streamlit que carga el
# clasificador entrenado en pre_class/ y, para cualquier lead
# de Cañadata que elijas, te devuelve la probabilidad de que
# convierta. Esta misma función la llamará el LLM mañana
# desde paso_6 (modo operador).
#
# ── ¿Qué tienes que arreglar? ──────────────────────────────
#
# Hay DOS huecos marcados con `___`. Tu trabajo es rellenarlos.
# Las pistas están en los comentarios justo encima.
#
# ── Cómo trabajamos cada hueco ─────────────────────────────
#
#   1. Lee el comentario: qué entra y qué tiene que salir.
#   2. Responde a la PREGUNTA antes de escribir nada.
#   3. Rellena el hueco.
#   4. Haz la COMPROBACIÓN. Si no se cumple, el hueco está mal
#      aunque la app no dé ningún error.
#
# Lo que importa no es teclear la línea: es saber de dónde sale
# y cómo sabrías que está mal.
#
# El error rojo va bajando de hueco en hueco. Mientras quede
# alguno por rellenar verás un error: es el siguiente hueco,
# no algo que hayas roto.
#
# ── Tres palabras que vas a ver en pantalla ────────────────
#
# Los datos son sintéticos. Cada lead se generó a partir de uno
# de tres perfiles, su "arquetipo plantado":
#
#   quick_mover   empresa pequeña que decide rápido
#   strategic     empresa grande, ciclo largo, muchas reuniones
#   tire_kicker   viene a mirar y casi nunca compra
#
# Esa etiqueta no la ve ningún modelo. Está para que tú puedas
# comprobar después si el modelo acierta.
#
# ── Cómo ejecutar ──────────────────────────────────────────
#
# Desde la raíz del proyecto OMDA14_ML:
#
#   streamlit run session1/exercises/paso_1.py
#
# Si Streamlit abre el navegador y ves un selector de leads
# en la barra lateral, vas bien. Si la app se rompe, lee el
# error en rojo y mira el `___` correspondiente.
#
# ============================================================

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# ── Configuración de la página ─────────────────────────────
st.set_page_config(page_title="Cañadata — paso 1", page_icon="🎯", layout="wide")


# ── Carga de datos y modelo (cacheada) ─────────────────────
#
# Streamlit re-ejecuta el archivo en cada interacción.
# `@st.cache_data` y `@st.cache_resource` guardan el resultado
# de estas funciones para que no se recargue en cada click.

@st.cache_data
def load_data() -> pd.DataFrame:
    """Carga el dataset Cañadata limpio (el que produjo el notebook de pre-clase)."""
    return pd.read_csv(ROOT / "data" / "canadata_leads_clean.csv")


@st.cache_resource
def load_classifier() -> dict:
    """Carga el clasificador que entrenaste en el notebook de pre-clase."""
    # ── HUECO 1 ────────────────────────────────────────────
    # Usa joblib.load(...) para cargar el archivo:
    #     ROOT / "session1" / "models" / "classifier.pkl"
    #
    # Ejemplo de uso:
    #     joblib.load("ruta/al/archivo.pkl")
    #
    # PREGUNTA: ¿qué hay dentro de ese archivo? Búscalo en
    # pre_class/1_classical_models.ipynb: la celda de
    # clasificación acaba con un joblib.dump(...). Lo que se
    # guardó allí es lo que recibes aquí. No es solo el modelo:
    # ¿para qué crees que se guardó cada una de las otras cosas?
    #
    # COMPROBACIÓN: al recargar aparece el título y, debajo,
    # "clasificador: `xgboost`" o "`random_forest`" con 25
    # features. El error baja al HUECO 2.
    # ──────────────────────────────────────────────────────
    return ___


# ── Helper: construye la matriz de features para un lead ───
#
# El modelo se entrenó con un X one-hot encoded. Para predecir
# sobre UN lead, tenemos que reconstruir ese mismo formato.
# Esto NO es un hueco — léelo y entiende qué hace.
#
# PREGUNTA: un lead tiene 10 campos de entrada y el modelo
# espera 25 columnas. ¿De dónde salen las otras 15? ¿Y qué le
# pasa a un lead de un país que el modelo no vio al entrenar?
# (Pista: mira get_dummies y la última línea, el reindex.)

CLF_INPUT_COLS = [
    "industry", "company_size", "country", "source", "demo_requested",
    "emails_opened", "response_time_hours", "n_meetings",
    "decision_maker_contacted", "quoted_acv_eur",
]


def build_X_for_lead(lead: dict, training_features: list[str]) -> pd.DataFrame:
    """Devuelve un DataFrame de 1 fila con las mismas columnas que vio el modelo."""
    df = pd.DataFrame([{k: lead[k] for k in CLF_INPUT_COLS}])
    X = pd.get_dummies(df, columns=["industry", "country", "source"])
    for col in ["demo_requested", "decision_maker_contacted"]:
        X[col] = X[col].astype(int)
    return X.reindex(columns=training_features, fill_value=0)


# ── App ────────────────────────────────────────────────────

df = load_data()
classifier = load_classifier()
clf_model = classifier["model"]
clf_features = classifier["feature_names"]

st.title("🎯 Cañadata — paso 1: clasifica un lead")
st.caption(
    f"{len(df):,} leads cargados · clasificador: `{classifier['kind']}` "
    f"con {len(clf_features)} features"
)

# ── Sidebar: selección de lead ─────────────────────────────
with st.sidebar:
    st.subheader("Selecciona un lead")
    lead_id = st.selectbox("lead_id", df["lead_id"].tolist())

lead = df[df["lead_id"] == lead_id].iloc[0].to_dict()

# ── Layout principal: datos a la izquierda, predicción a la derecha ──
col_data, col_pred = st.columns([2, 1])

with col_data:
    st.subheader("Datos del lead")
    visible_fields = [
        "company_name", "industry", "company_size", "country", "source",
        "signup_date", "demo_requested", "emails_opened", "response_time_hours",
        "n_meetings", "decision_maker_contacted", "quoted_acv_eur",
    ]
    st.json({k: lead[k] for k in visible_fields})

    if isinstance(lead.get("company_description"), str) and lead["company_description"]:
        st.caption("**Descripción libre** (lo que verá el LLM en S2):")
        st.write(f"_{lead['company_description']}_")

with col_pred:
    st.subheader("Predicción del clasificador")

    X_lead = build_X_for_lead(lead, clf_features)

    # ── HUECO 2 ────────────────────────────────────────────
    # `clf_model.predict_proba(X_lead)` devuelve una matriz
    # (n_samples, n_classes). Para 1 lead y clasificación
    # binaria es de forma (1, 2). La columna 0 es la
    # probabilidad de NO convertir; la columna 1 es la
    # probabilidad de SÍ convertir.
    #
    # Quédate con la probabilidad de convertir: [0, 1].
    #
    # PREGUNTA: mira los datos del lead a la izquierda. De 0 a
    # 100, ¿tú dirías que firma? Apunta tu número antes de ver
    # el del modelo. ¿Y por qué pedimos una probabilidad y no
    # directamente un sí o un no?
    #
    # COMPROBACIÓN: en pantalla verás un porcentaje que cambia al
    # cambiar de lead. Busca un `tire_kicker` (el arquetipo se ve
    # abajo a la derecha; por ejemplo L0586): casi todos salen
    # muy por debajo del 50%. Si solo ves 0,0% y 100,0%, has
    # usado `predict` en vez de `predict_proba`: no da error,
    # pero ya ha decidido por ti.
    # ──────────────────────────────────────────────────────
    proba = ___

    st.metric("P(convertir)", f"{proba:.1%}")

    if proba >= 0.5:
        st.success("✓ Lead probable de convertir")
    else:
        st.warning("✗ Lead poco probable de convertir")

    st.divider()
    st.caption(
        f"**Realidad** · convirtió: `{lead['converted']}` · "
        f"arquetipo plantado: `{lead['lead_segment_truth']}`"
    )

# ── ¿Qué pesa más para el clasificador? ────────────────────
#
# El modelo (xgboost por defecto) aprende solo qué features importan. Si una feature
# que TÚ creías clave no aparece en el top, o si algo raro está arriba,
# vuelve a mirar los datos. La importancia es una pista, no un veredicto.
with st.expander("¿Qué features pesan más en el clasificador?"):
    importances = pd.Series(clf_model.feature_importances_, index=clf_features)
    top10 = importances.sort_values(ascending=False).head(10)
    st.bar_chart(top10)
    st.dataframe(top10.rename("importancia").round(3))
    st.caption(
        "Top 10 por `feature_importances_`. Cuanto más alta la barra, "
        "más usa el modelo esa feature para decidir. Ojo: el gráfico "
        "ordena las barras por nombre, no de mayor a menor; la tabla sí "
        "va de mayor a menor. La importancia dice cuánto mira el modelo "
        "una columna, no en qué sentido empuja. Las dummies de "
        "`industry`/`country`/`source` aparecen separadas por valor."
    )

st.divider()
st.subheader("🚀 Si te quedas con ganas")
st.markdown(
    """
- Cambia el lead seleccionado y observa cómo cambia la probabilidad. ¿Es coherente con los features?
- Filtra el dropdown a solo los `tire_kicker` (verás muchos no-convertibles). ¿Cuántos predice el modelo como convertibles? Esos son tus falsos positivos.
- Añade un `st.slider` para que puedas overrider `n_meetings` del lead seleccionado. Construye un nuevo `lead` con ese override y vuelve a predecir. ¿Cómo cambia la probabilidad?
- En el expander de feature_importances: ¿coinciden las top con las que TÚ pensabas que importaban? Si algo raro está arriba (o abajo), eso es señal de revisar los datos.
"""
)
