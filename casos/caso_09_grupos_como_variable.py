# ============================================================
# Caso 9 · Agrupar primero, predecir después
# ============================================================
#
# LA IDEA
#   Primero agrupas los leads por parecido (clustering). Luego
#   usas el grupo como una variable más en otro modelo, o
#   entrenas un modelo por grupo. Es un encadenado habitual:
#   "detecto tipos de empresa y luego predigo con el tipo".
#
# DÓNDE TROPIEZA
#   1. El grupo no trae información nueva si sale de las mismas
#      columnas que el segundo modelo ya ve. Es un resumen.
#   2. Si entre las columnas con las que agrupas va el resultado
#      (o algo que lo delata), el grupo lo arrastra dentro. Es la
#      fuga del caso 1, con un paso más para esconderla.
#   3. Los números de grupo no significan nada. Si vuelves a
#      entrenar el agrupador, el grupo 2 de hoy puede ser el 0
#      de mañana, y el segundo modelo no se entera.
#
# QUÉ HACER
#   Ajusta la escala y el agrupador sólo con los leads de
#   entrenamiento, y asigna grupo a los demás con `predict`.
#   Agrupa con información que el segundo modelo no tenga
#   (texto, comportamiento, otra fuente). Guarda el agrupador
#   junto al modelo que lo usa y reentrénalos a la vez. Dale a
#   cada grupo un nombre que salga de los datos, no un número.
#
#   python casos/caso_09_grupos_como_variable.py
# ============================================================

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from comun import cabecera, fila, leads, matriz, partir

df = leads()
y = df["converted"].astype(int)
entreno, prueba = partir(df)
X = matriz(df)


def agrupar(tabla, semilla=0):
    """Escala y KMeans ajustados con los leads de entrenamiento. Devuelve el grupo de cada lead."""
    escala = StandardScaler().fit(tabla.loc[entreno])
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=semilla).fit(escala.transform(tabla.loc[entreno]))
    return pd.Series(kmeans.predict(escala.transform(tabla)), index=tabla.index)


def columnas(grupo):
    return pd.get_dummies(grupo, prefix="grupo").astype(float)


def entrenar(variables):
    modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return modelo.fit(variables.loc[entreno], y[entreno])


def auc(modelo, variables):
    return f"{roc_auc_score(y[prueba], modelo.predict_proba(variables.loc[prueba])[:, 1]):.3f}"


grupo = agrupar(X)

cabecera("Caso 9 · Agrupar primero, predecir después")
print("  Tres grupos, hechos con los leads de entrenamiento:")
for numero in sorted(grupo.unique()):
    dentro = grupo[entreno] == numero
    fila(f"Grupo {numero}", f"{int(dentro.sum())} leads", f"firma el {y[entreno][dentro].mean():.0%}")
print()
print("  AUC sobre los 140 leads de prueba")
fila("Sólo el grupo", auc(entrenar(columnas(grupo)), columnas(grupo)), "el grupo resume mucho")
fila("Las columnas de siempre", auc(entrenar(X), X))
junto = pd.concat([X, columnas(grupo)], axis=1)
fila("Las columnas de siempre y el grupo", auc(entrenar(junto), junto), "casi nada nuevo")

print()
print("  Tropiezo 2: agrupar con el resultado dentro")
grupo_con_fuga = agrupar(X.assign(converted=y.astype(float)))
fila("Sólo el grupo, hecho con `converted`", auc(entrenar(columnas(grupo_con_fuga)), columnas(grupo_con_fuga)),
     "sube sin motivo")

print()
print("  Tropiezo 3: reentrenar el agrupador y no el modelo")
modelo_viejo = entrenar(columnas(grupo))
for semilla in range(1, 30):
    grupo_nuevo = agrupar(X, semilla)
    if (grupo_nuevo != grupo).mean() > 0.5:
        break
print("  Mismo algoritmo, mismos datos, otra semilla. Filas: grupo de antes. Columnas: grupo de ahora.")
cruce = pd.crosstab(grupo.rename("antes"), grupo_nuevo.rename("ahora"))
for linea in cruce.to_string().splitlines():
    print("    " + linea)
fila("Modelo de antes con los grupos de antes", auc(modelo_viejo, columnas(grupo)))
fila("Modelo de antes con los grupos de ahora", auc(modelo_viejo, columnas(grupo_nuevo)), "los números ya no significan lo mismo")
