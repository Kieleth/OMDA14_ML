# ============================================================
# paso_3.py — Cierra el dashboard con series temporales
# ============================================================
#
# ── Qué construyes ──────────────────────────────────────────
#
# Tienes el dashboard del paso_2 con 3 paneles (clasificación,
# regresión, clustering). Falta el cuarto: series temporales.
#
# Vas a añadir:
#   1. Una sección "Histórico mensual de conversiones" que
#      muestra la serie histórica que aprendió el modelo.
#   2. Un forecast para los próximos N meses, con N controlado
#      por un slider.
#
# Casi todo es nuevo: una serie temporal y un modelo (Prophet)
# que no habías usado. Lo leemos juntos, hueco a hueco. Igual
# que antes: PREGUNTA, rellenar, COMPROBACIÓN.
#
# Hasta que rellenes el HUECO 6 verás un error rojo al final de
# la página. Es el hueco que aún falta, no algo que hayas roto.
#
# ── Huecos ──────────────────────────────────────────────────
#
# SEIS huecos marcados con `___`:
#   - HUECO 1: cargar timeseries.pkl
#   - HUECO 2: extraer la serie histórica del pkl
#   - HUECO 3: extraer el modelo Prophet del pkl
#   - HUECO 4: extraer la serie de forecast (sólo yhat) del DataFrame fc
#   - HUECO 5: el bridge para que histórico y forecast conecten visualmente
#   - HUECO 6: la banda de incertidumbre (yhat_lower / yhat_upper en plotly)
#
# ── Cómo ejecutar ──────────────────────────────────────────
#
#   streamlit run session1/exercises/paso_3.py
#
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

st.set_page_config(page_title="Cañadata — paso 3", page_icon="🎯", layout="wide")


# ── Carga de todo ──────────────────────────────────────────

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
    # ── HUECO 1 ────────────────────────────────────────────
    # Carga ROOT / "session1" / "models" / "timeseries.pkl"
    # con joblib.load(...).
    # El pkl tiene tres cosas: 'model' (Prophet ya entrenado),
    # 'history' (pd.Series con la historia mensual) y
    # 'validation_mape' (MAPE en hold-out de los últimos 3 meses).
    #
    # PREGUNTA: ¿por qué se guardó la historia junto al modelo?
    # ¿Qué tendrías que hacer en el dashboard si no estuviera?
    #
    # COMPROBACIÓN: al recargar vuelven a verse los tres paneles
    # del paso_2 y el error baja al HUECO 2.
    # ──────────────────────────────────────────────────────
    return ___


# ── Helpers (igual que en paso_2) ──────────────────────────

CLF_INPUT_COLS = [
    "industry", "company_size", "country", "source", "demo_requested",
    "emails_opened", "response_time_hours", "n_meetings",
    "decision_maker_contacted", "quoted_acv_eur",
]
REG_INPUT_COLS = [c for c in CLF_INPUT_COLS if c != "quoted_acv_eur"]


def eur(x: float) -> str:
    """Euros con punto de miles, a la española: 4.115 €."""
    return f"{x:,.0f}".replace(",", ".") + " €"


def build_X(lead: dict, columns: list[str], training_features: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([{k: lead[k] for k in columns}])
    cat_cols = [c for c in ["industry", "country", "source"] if c in columns]
    X = pd.get_dummies(df, columns=cat_cols)
    for col in ["demo_requested", "decision_maker_contacted"]:
        if col in X.columns:
            X[col] = X[col].astype(int)
    return X.reindex(columns=training_features, fill_value=0)


# ── App ────────────────────────────────────────────────────

df = load_data()
classifier = load_classifier()
regressor = load_regressor()
clusterer = load_clusterer()
ts = load_timeseries()

st.title("🎯 Cañadata — paso 3: dashboard completo")
st.caption(f"{len(df):,} leads · 4 modelos servidos · ML clásico end-to-end")

with st.sidebar:
    st.subheader("Lead")
    lead_id = st.selectbox("lead_id", df["lead_id"].tolist())
    st.divider()
    st.subheader("Forecast")
    forecast_months = st.slider("Meses a predecir", min_value=1, max_value=12, value=6)

lead = df[df["lead_id"] == lead_id].iloc[0].to_dict()

# ── Datos del lead ─────────────────────────────────────────
st.subheader("Datos del lead")
visible = ["company_name", "industry", "company_size", "country", "source",
           "demo_requested", "emails_opened", "response_time_hours",
           "n_meetings", "decision_maker_contacted", "quoted_acv_eur"]
st.json({k: lead[k] for k in visible})

# ── Tres paneles del paso_2 ────────────────────────────────
col_clf, col_reg, col_clu = st.columns(3)

with col_clf:
    st.subheader("🎯 Clasificación")
    X_clf = build_X(lead, CLF_INPUT_COLS, classifier["feature_names"])
    proba = classifier["model"].predict_proba(X_clf)[0, 1]
    st.metric("P(convertir)", f"{proba:.1%}")
    st.caption(f"realidad: `{lead['converted']}`")

with col_reg:
    st.subheader("💰 Regresión (ACV)")
    X_reg = build_X(lead, REG_INPUT_COLS, regressor["feature_names"])
    acv_pred = np.exp(regressor["model"].predict(X_reg))[0]
    st.metric("ACV predicho", eur(acv_pred))
    st.caption(f"cotizado real: `{eur(lead['quoted_acv_eur'])}`")

with col_clu:
    st.subheader("🔮 Clustering")
    X_clu = build_X(lead, REG_INPUT_COLS, clusterer["feature_names"])
    X_scaled = clusterer["scaler"].transform(X_clu)
    cluster_id = clusterer["model"].predict(X_scaled)[0]
    st.metric("Cluster", f"#{cluster_id}")
    st.caption(f"arquetipo plantado: `{lead['lead_segment_truth']}`")

# ── Series temporales (NUEVO) ──────────────────────────────
#
# Qué cuenta la serie: para cada mes, cuántos de los leads que
# ENTRARON ese mes (signup_date) acabaron firmando. No es el mes
# de la firma: es el mes de entrada de los leads que firmaron.
st.divider()
st.subheader("📈 Histórico de conversiones + forecast")

# ── HUECO 2 ────────────────────────────────────────────────
# Saca la historia mensual del pkl. Es una pd.Series con
# index de fechas mensuales y valores = nº de conversiones.
#   ts["history"]
#
# COMPROBACIÓN (la podrás hacer cuando esté el HUECO 5, que es
# cuando se pinta la gráfica): la línea gris de debajo dirá
# "Historia: 24 meses", de enero de 2024 a diciembre de 2025, y
# el último mes es el más alto de la serie.
# ──────────────────────────────────────────────────────────
history: pd.Series = ___

# ── HUECO 3 ────────────────────────────────────────────────
# Saca el modelo Prophet del pkl.
#   ts["model"]  →  Prophet ya entrenado
# ──────────────────────────────────────────────────────────
ts_model = ___

# Estos dos pasos están pre-rellenados — son mecánicos y no son la lección.
# `fc` es el DataFrame completo que devuelve Prophet, con columnas
# ds, yhat, yhat_lower, yhat_upper, trend, ...
# Son nombres de Prophet: `ds` es la fecha, `yhat` la predicción
# central y `yhat_lower` / `yhat_upper` los bordes de su margen.
# `freq="MS"` quiere decir "un dato por mes".
future = ts_model.make_future_dataframe(periods=forecast_months, freq="MS")
fc = ts_model.predict(future)

# ── HUECO 4 ────────────────────────────────────────────────
# Saca la serie de forecast (sólo los valores centrales de yhat, los
# últimos forecast_months meses) como pd.Series con index de fechas.
#
# Pista — UNA LÍNEA:
#   forecast = fc.set_index("ds")["yhat"].iloc[-forecast_months:]
#
# PREGUNTA: `fc` tiene una fila por cada mes de la historia y
# además los meses futuros. ¿Por qué nos quedamos solo con las
# últimas `forecast_months` filas? Antes de verlo: la serie
# acaba en su mejor mes. ¿Cuántas conversiones esperas el mes
# siguiente? Apunta tu número.
#
# COMPROBACIÓN: `forecast` tiene tantos valores como marca el
# slider, y sus fechas empiezan justo después de la última de
# `history`.
# ──────────────────────────────────────────────────────────
forecast: pd.Series = ___

# ── HUECO 5 ────────────────────────────────────────────────
# El DataFrame ya está montado. Lo que falta es el **bridge**: una
# línea que conecte el último valor histórico con el primero del
# forecast. Sin ella, la gráfica tiene un hueco visual (porque la
# última fecha histórica tiene forecast=NaN y la primera fecha del
# forecast tiene histórico=NaN).
#
# Pista — UNA LÍNEA exacta:
#
#   chart_df.loc[history.index[-1], "forecast"] = history.iloc[-1]
#
# Repite el último histórico en la columna forecast en esa misma
# fecha. Streamlit dibuja las dos columnas y la transición queda
# continua.
#
# COMPROBACIÓN: pruébalo primero SIN el puente (escribe `pass`
# en su lugar) y mira el corte en la gráfica. Luego pon el
# puente: la línea queda continua.
# ──────────────────────────────────────────────────────────
chart_df = pd.DataFrame({"histórico": history, "forecast": forecast})
___   # ← escribe aquí el bridge (1 línea)

st.line_chart(chart_df, height=300)
st.caption(
    f"Historia: {len(history)} meses · "
    f"Forecast: {forecast_months} meses · "
    f"Total proyectado: {forecast.sum():.0f} conversiones · "
    f"MAPE en hold-out: {ts.get('validation_mape', 0):.1f}%"
)
st.caption(
    "MAPE en hold-out: el notebook apartó los 3 últimos meses, entrenó "
    "sin ellos, los predijo y midió cuánto falló de media, en porcentaje. "
    "Tres meses son pocos: tómalo como una pista."
)
with st.expander("Ver el forecast mes a mes"):
    st.dataframe(forecast.round(1).rename("conversiones previstas"))

# ── La banda de incertidumbre ─────────────────────────────
#
# Una predicción de futuro NO es una línea: lleva un margen. La
# línea de arriba era el centro. Prophet ya te calculó los bordes
# en `fc["yhat_lower"]` y `fc["yhat_upper"]` (intervalo al 80% por
# defecto). Sólo hay que pintarlos.
#
# En muchas series ese margen se abre cuanto más lejos miras, como
# un cono. No lo des por hecho: aquí lo vas a comprobar.
st.divider()
st.subheader("🎯 La banda de incertidumbre")

forecast_dates = forecast.index
yhat_upper = fc.set_index("ds")["yhat_upper"].iloc[-forecast_months:]
yhat_lower = fc.set_index("ds")["yhat_lower"].iloc[-forecast_months:]

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=history.index, y=history.values,
    name="histórico", line=dict(color="steelblue"),
))
fig.add_trace(go.Scatter(
    x=forecast_dates, y=forecast.values,
    name="forecast (yhat)", line=dict(color="darkorange"),
))

# ── HUECO 6 ────────────────────────────────────────────────
# Falta la traza que dibuja la BANDA (el cono). Plotly hace esto
# con un único Scatter de fill="toself" y un truco: la x va "ida y
# vuelta" (fechas hacia adelante + las MISMAS fechas hacia atrás), y
# la y va "upper hacia adelante + lower hacia atrás". Cuando rellenas
# con `fill="toself"`, queda un polígono cerrado entre las dos curvas.
#
# Pista — copia esta traza tal cual:
#
#   fig.add_trace(go.Scatter(
#       x=list(forecast_dates) + list(forecast_dates[::-1]),
#       y=list(yhat_upper) + list(yhat_lower[::-1]),
#       fill="toself",
#       fillcolor="rgba(255,165,0,0.15)",
#       line=dict(color="rgba(0,0,0,0)"),
#       name="banda 80%",
#       showlegend=True,
#   ))
#
# Ojo si copias la pista: la traza va pegada al margen izquierdo,
# sin espacios delante de `fig.add_trace`. Si la descomentas con
# Cmd+/ o Ctrl+/ quedan dos espacios delante de cada línea y
# Python da IndentationError: bórralos.
#
# PREGUNTA: "banda al 80%" quiere decir que el modelo espera que
# el valor real caiga dentro 8 de cada 10 meses. Antes de mover
# el slider: ¿crees que la banda será más ancha a 12 meses que a
# 1 mes?
#
# COMPROBACIÓN: aparece una franja naranja alrededor del
# forecast. Debajo del gráfico tienes su anchura en el primer mes
# y en el último. Pon el slider en 1 y luego en 12 y compáralas.
# ¿Has acertado la apuesta?
# ──────────────────────────────────────────────────────────
___

st.plotly_chart(fig, use_container_width=True)
ancho = yhat_upper - yhat_lower
st.caption(
    f"Anchura de la banda: {ancho.iloc[0]:.1f} conversiones en el primer "
    f"mes del forecast y {ancho.iloc[-1]:.1f} en el último. Los bordes se "
    "calculan por muestreo: bailan unas décimas cada vez que recargas."
)
st.caption(
    "La banda dice entre qué valores espera el modelo que caiga cada "
    "mes, 8 de cada 10 veces. Compara su anchura con el slider en 1 y "
    "en 12 meses. Si una banda no se ensancha al alejarte, no es una "
    "garantía: puede que el modelo esté demasiado seguro de la "
    "tendencia. Se comprueba mirando si los meses que ya conocemos caen "
    "dentro de ella (es el primer reto 🚀 de abajo)."
)

st.divider()
st.subheader("🚀 Si te quedas con ganas")
st.markdown(
    """
- **Compara el cono vs realidad** sobre los últimos 3 meses: usa `model.predict()` sobre las fechas que ya están en `history` y mira si los valores reales caen DENTRO o FUERA del intervalo `[yhat_lower, yhat_upper]`. Si caen fuera mucho, el modelo está mal calibrado.
- **Forecast por arquetipo**: separa la serie histórica por `lead_segment_truth` y entrena tres Prophet. ¿La forma del forecast cambia mucho?
- **Componentes del modelo**: `model.plot_components(forecast)` te separa tendencia, estacionalidad anual, festivos. Útil para entender qué aprendió Prophet.
- **Cross-validation interna**: `from prophet.diagnostics import cross_validation`. Te da MAPE / RMSE rolling, mucho más honesto que un único hold-out.
"""
)
