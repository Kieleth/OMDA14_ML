# ============================================================
# Caso 4 · Demasiadas columnas para tan pocos leads
# ============================================================
#
# QUÉ PASA
#   Tienes 557 leads para entrenar. Cada columna que añades
#   reparte esos leads en un espacio más grande. Con muchas
#   columnas, todos los leads quedan lejos de todos, y "el más
#   parecido" deja de significar algo. Es la maldición de la
#   dimensionalidad. Los modelos que comparan distancias (KNN,
#   KMeans) son los primeros en caer.
#
#   Las columnas de más llegan solas: una columna por palabra
#   de la descripción, una por cada valor de una categoría con
#   cientos de valores, o cincuenta indicadores "por si acaso".
#
# CÓMO SE NOTA
#   Añades columnas y la métrica de prueba baja en vez de subir.
#   El vecino más cercano y el más lejano quedan casi a la misma
#   distancia.
#
# QUÉ HACER
#   Cuenta filas por columna antes de añadir nada. Quita lo que
#   no aporte. Si necesitas muchas columnas, usa modelos que
#   elijan variables (árboles, regresión con penalización) o
#   reduce antes (PCA, selección de variables).
#
#   python casos/caso_04_demasiadas_columnas.py
# ============================================================

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from comun import cabecera, leads, matriz, partir

df = leads()
y = df["converted"].astype(int)
entreno, prueba = partir(df)
X = matriz(df)
azar = np.random.default_rng(0)

cabecera("Caso 4 · Demasiadas columnas para tan pocos leads")
print(f"  Leads para entrenar: {len(entreno)}. Columnas con información: {X.shape[1]}.")
print("  Añadimos columnas de ruido puro, que no dicen nada de ningún lead.")
print()
print(f"  {'columnas de ruido':<20}{'AUC vecinos':>12}{'AUC bosque':>12}{'cercano / lejano':>19}")

for ruido in [0, 10, 50, 200, 1000]:
    extra = pd.DataFrame(azar.normal(size=(len(df), ruido)), index=df.index,
                         columns=[f"ruido_{i}" for i in range(ruido)])
    ancha = pd.concat([X, extra], axis=1)
    escala = StandardScaler().fit(ancha.loc[entreno])
    X_entreno, X_prueba = escala.transform(ancha.loc[entreno]), escala.transform(ancha.loc[prueba])

    vecinos = KNeighborsClassifier(n_neighbors=15).fit(X_entreno, y[entreno])
    bosque = RandomForestClassifier(n_estimators=300, random_state=0).fit(X_entreno, y[entreno])
    auc_vecinos = roc_auc_score(y[prueba], vecinos.predict_proba(X_prueba)[:, 1])
    auc_bosque = roc_auc_score(y[prueba], bosque.predict_proba(X_prueba)[:, 1])

    # Para cada lead de prueba: distancia al lead de entrenamiento más cercano, entre la del más lejano.
    distancias = pairwise_distances(X_prueba, X_entreno)
    cociente = (distancias.min(axis=1) / distancias.max(axis=1)).mean()

    print(f"  {ruido:<20}{auc_vecinos:>12.3f}{auc_bosque:>12.3f}{cociente:>19.2f}")

print()
print("  Un cociente cerca de 1 quiere decir que el vecino más cercano está casi tan lejos como el más lejano.")
