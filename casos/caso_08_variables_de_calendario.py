# ============================================================
# Caso 8 · Sacar variables de una fecha
# ============================================================
#
# EL TRUCO
#   Un modelo no sabe leer "2025-11-17". Sí sabe leer "lunes" y
#   "noviembre". De una fecha salen variables: día de la semana,
#   mes, fin de semana, trimestre, festivo. Con ellas, una serie
#   temporal se puede tratar como una tabla normal y entrenar
#   con cualquier modelo.
#
# DÓNDE TROPIEZA
#   1. El mes como número. Para un modelo lineal, diciembre (12)
#      queda lejísimos de enero (1), y son vecinos. Mejor una
#      columna por mes, o seno y coseno del mes.
#   2. Pocos años. Con dos años de datos, el modelo ha visto un
#      solo noviembre antes de predecir el siguiente. Lo que
#      aprende del mes sale de un ejemplo.
#   3. La partición. Sigue siendo una serie: la prueba es el
#      final (caso 7).
#
# QUÉ HACER
#   Empieza por el día de la semana: se repite 52 veces al año
#   y se aprende pronto. Añade el mes cuando tengas varios años.
#   Mira el error por día, no sólo el total.
#
#   python casos/caso_08_variables_de_calendario.py
# ============================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from comun import cabecera, fila, leads

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

df = leads()

# Leads que entran cada día. Los días sin leads cuentan como 0.
dias = df.set_index("signup_date").resample("D").size().rename("leads").to_frame()

# El truco: de la fecha salen las variables.
dias["dia_semana"] = dias.index.day_of_week          # 0 = lunes, 6 = domingo
dias["mes"] = dias.index.month                     # 1 a 12
dias["mes_seno"] = np.sin(2 * np.pi * dias["mes"] / 12)
dias["mes_coseno"] = np.cos(2 * np.pi * dias["mes"] / 12)

una_por_dia = pd.get_dummies(dias["dia_semana"], prefix="dia").astype(float)
una_por_mes = pd.get_dummies(dias["mes"], prefix="mes").astype(float)

# La prueba es el final: el último trimestre de 2025.
prueba = dias.index >= "2025-10-01"
entreno = ~prueba
reales = dias.loc[prueba, "leads"]


def prever(variables):
    modelo = LinearRegression().fit(variables[entreno], dias.loc[entreno, "leads"])
    return pd.Series(modelo.predict(variables[prueba]), index=reales.index)


def error(prevision):
    return f"{mean_absolute_error(reales, prevision):.3f}"


sin_calendario = pd.Series(dias.loc[entreno, "leads"].mean(), index=reales.index)
con_dia = prever(una_por_dia)
completo = prever(pd.concat([una_por_dia, una_por_mes], axis=1))
# Lo mejor que podría hacer el calendario: saber de antemano la media real de cada día de la semana.
media_real_por_dia = reales.groupby(reales.index.day_of_week).transform("mean")

cabecera("Caso 8 · Sacar variables de una fecha")
print("  Leads por día en el último trimestre, según el día de la semana")
print()
print(f"  {'':<12}{'entraron':>10}{'sin calendario':>17}{'con día de la semana':>23}")
for numero, nombre in enumerate(DIAS):
    es_ese_dia = reales.index.day_of_week == numero
    print(f"  {nombre:<12}{reales[es_ese_dia].mean():>10.2f}{sin_calendario[es_ese_dia].mean():>17.2f}"
          f"{con_dia[es_ese_dia].mean():>23.2f}")
print()
print("  Error medio por día en el último trimestre")
fila("Sin calendario (la media de siempre)", error(sin_calendario))
fila("Día de la semana", error(con_dia))
fila("Día de la semana y mes como número", error(prever(pd.concat([una_por_dia, dias[["mes"]]], axis=1))))
fila("Día de la semana y seno y coseno del mes", error(prever(pd.concat([una_por_dia, dias[["mes_seno", "mes_coseno"]]], axis=1))))
fila("Día de la semana y una columna por mes", error(completo))
fila("Sabiendo la media real de cada día", error(media_real_por_dia), "inalcanzable: es el suelo")
print()
print("  El día de la semana acierta la forma: más leads entre semana, menos el fin de semana.")
print("  El nivel no sale del calendario. Con uno o dos leads al día, casi todo el error es azar.")
print()
print(f"  En el trimestre entraron {int(reales.sum())} leads. El modelo más completo previó {completo.sum():.0f}.")
print("  Lo que sabe de octubre, noviembre y diciembre lo aprendió de un solo año.")
