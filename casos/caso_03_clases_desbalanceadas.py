# ============================================================
# Caso 3 · Acertar el 92 % sin encontrar nada
# ============================================================
#
# QUÉ PASA
#   Quieres detectar los contratos grandes: leads que firman
#   por 15.000 euros o más. Son 53 de 697. Un modelo que diga
#   siempre "no" acierta el 92 % y no encuentra ninguno. Con un
#   objetivo así de raro, el acierto global no dice nada.
#
# CÓMO SE NOTA
#   Acierto alto, y al mirar cuántos positivos encuentra el
#   modelo, salen muy pocos. Compara siempre con el acierto de
#   decir "no" a todo.
#
# QUÉ HACER
#   Mide lo que te importa: de los contratos grandes, cuántos
#   encuentras, y de los que señalas, cuántos lo son. Luego
#   mueve el umbral, o da más peso a la clase rara. Las dos
#   cosas cambian aciertos por falsas alarmas: cuántas falsas
#   alarmas aguanta el equipo comercial es una decisión de
#   negocio, no del modelo.
#
#   python casos/caso_03_clases_desbalanceadas.py
# ============================================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from comun import VARIABLES, cabecera, leads, matriz

df = leads()
grande = (df["converted"] & (df["quoted_acv_eur"] >= 15_000)).astype(int)
# Todavía no hay oferta enviada: el importe no puede ser una variable.
X = matriz(df, [c for c in VARIABLES if c != "quoted_acv_eur"])

# Con 53 positivos, una sola partición deja unos 10 en la prueba. Mejor cinco turnos:
# cada lead se predice con un modelo que no lo vio.
turnos = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def probabilidades(**opciones):
    modelo = RandomForestClassifier(n_estimators=300, random_state=0, **opciones)
    return cross_val_predict(modelo, X, grande, cv=turnos, method="predict_proba")[:, 1]


def informe(etiqueta, senalados):
    aciertos = int((senalados == grande).sum())
    encontrados = int((senalados & grande).sum())
    print(f"  {etiqueta:<34}{aciertos / len(df):>7.1%}{encontrados:>9} de {grande.sum()}{int(senalados.sum()):>11}")


normal = probabilidades()
con_peso = probabilidades(class_weight="balanced")

cabecera("Caso 3 · Acertar el 92 % sin encontrar nada")
print(f"  Contratos grandes: {grande.sum()} de {len(df)} ({grande.mean():.1%})")
print()
print(f"  {'':<34}{'acierto':>7}{'encuentra':>15}{'señala':>11}")
informe('Decir siempre "no"', 0 * grande)
informe("Modelo, umbral 0.5", (normal >= 0.5).astype(int))
informe("Modelo con peso, umbral 0.5", (con_peso >= 0.5).astype(int))
informe("Modelo, umbral 0.2", (normal >= 0.2).astype(int))
informe("Modelo, umbral 0.1", (normal >= 0.1).astype(int))
