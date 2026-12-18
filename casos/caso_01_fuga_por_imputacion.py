# ============================================================
# Caso 1 · Rellenar huecos mirando la respuesta
# ============================================================
#
# QUÉ PASA
#   A una columna le faltan valores. Los rellenas con la media
#   de su grupo: "los que firmaron" y "los que no firmaron".
#   Parece más fino que una media general. Luego usas esa
#   columna para predecir quién firma. El relleno ya contiene
#   la respuesta, y el modelo la lee.
#
# CÓMO SE NOTA
#   La métrica sube mucho sin que hayas añadido información.
#   En producción el modelo acierta bastante menos que en tu
#   prueba, porque un lead nuevo no trae la respuesta y no
#   puedes rellenarlo igual.
#
# QUÉ HACER
#   Rellena sólo con cosas que conozcas de un lead nuevo, y
#   calcula el relleno con los datos de entrenamiento. Pregunta
#   de control para cualquier columna: "¿podría calcular esto
#   el día que entra el lead?".
#
#   python casos/caso_01_fuga_por_imputacion.py
# ============================================================

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from comun import cabecera, fila, leads, matriz, partir

COLUMNA = "response_time_hours"

df = leads()
y = df["converted"].astype(int)
entreno, prueba = partir(df)

# El CRM no guardó el tiempo de respuesta en 4 de cada 10 leads.
# Los borramos nosotros, al azar, para poder reproducir el caso.
azar = np.random.default_rng(0)
df.loc[azar.random(len(df)) < 0.4, COLUMNA] = np.nan


def entrenar(tabla):
    modelo = RandomForestClassifier(n_estimators=300, random_state=0)
    return modelo.fit(matriz(tabla).loc[entreno], y[entreno])


def auc(modelo, tabla):
    prob = modelo.predict_proba(matriz(tabla).loc[prueba])[:, 1]
    return f"{roc_auc_score(y[prueba], prob):.3f}"


# MAL: cada hueco se rellena con la media de su grupo, y el grupo es la respuesta.
media_por_grupo = df.groupby("converted")[COLUMNA].transform("mean")
con_fuga = df.assign(**{COLUMNA: df[COLUMNA].fillna(media_por_grupo)})
modelo_con_fuga = entrenar(con_fuga)

# BIEN: un solo valor para todos los huecos, sacado de los leads de entrenamiento.
mediana = df.loc[entreno, COLUMNA].median()
sin_fuga = df.assign(**{COLUMNA: df[COLUMNA].fillna(mediana)})
modelo_limpio = entrenar(sin_fuga)

cabecera("Caso 1 · Rellenar huecos mirando la respuesta")
medias = df.groupby("converted")[COLUMNA].mean()
print(f"  Leads sin tiempo de respuesta: {int(df[COLUMNA].isna().sum())} de {len(df)}")
print(f"  Relleno de los que firmaron: {medias[True]:.1f} h. De los que no: {medias[False]:.1f} h.")
print("  Dos valores exactos, uno por respuesta. El modelo sólo tiene que mirar cuál le ha tocado.")
print()
print("  AUC sobre los 140 leads de prueba")
fila("Relleno por grupo, medido en tu prueba", auc(modelo_con_fuga, con_fuga), "el número que enseñarías")
fila("El mismo modelo con leads nuevos", auc(modelo_con_fuga, sin_fuga), "lo que pasa en producción")
fila("Relleno con la mediana de entrenamiento", auc(modelo_limpio, sin_fuga), "el número honesto")
