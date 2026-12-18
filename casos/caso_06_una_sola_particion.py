# ============================================================
# Caso 6 · Un número sin margen ni referencia
# ============================================================
#
# QUÉ PASA
#   Partes los datos una vez, mides, y te quedas con ese número.
#   Con 140 leads de prueba, el número depende de qué leads
#   cayeron en la prueba. Otra partición, otro número. Y sin una
#   referencia tonta al lado (decir siempre "no"), no sabes si
#   el número es bueno.
#
# CÓMO SE NOTA
#   Cambias la semilla y el resultado se mueve varios puntos.
#   Dos modelos se turnan el primer puesto según la partición.
#
# QUÉ HACER
#   Repite la partición varias veces, o usa validación cruzada,
#   y da el rango, no un número. Pon siempre la referencia
#   tonta al lado. Y no declares ganador a un modelo por una
#   diferencia más pequeña que el vaivén entre particiones.
#
#   python casos/caso_06_una_sola_particion.py
# ============================================================

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score

from comun import cabecera, fila, leads, matriz, partir

df = leads()
y = df["converted"].astype(int)
X = matriz(df)

bosque, boosting, referencia = [], [], []
for semilla in range(20):
    entreno, prueba = partir(df, semilla)
    for modelo, resultados in [(RandomForestClassifier(n_estimators=200, random_state=0), bosque),
                               (GradientBoostingClassifier(random_state=0), boosting)]:
        modelo.fit(X.loc[entreno], y[entreno])
        resultados.append(roc_auc_score(y[prueba], modelo.predict_proba(X.loc[prueba])[:, 1]))
    referencia.append(1 - y[prueba].mean())

bosque, boosting = np.array(bosque), np.array(boosting)

cabecera("Caso 6 · Un número sin margen ni referencia")
print("  Los mismos datos y los mismos modelos, partidos de 20 maneras distintas.")
print()
print(f"  {'AUC':<24}{'mínimo':>9}{'mediana':>9}{'máximo':>9}")
print(f"  {'Random forest':<24}{bosque.min():>9.3f}{np.median(bosque):>9.3f}{bosque.max():>9.3f}")
print(f"  {'Gradient boosting':<24}{boosting.min():>9.3f}{np.median(boosting):>9.3f}{boosting.max():>9.3f}")
print()
fila("Particiones en las que gana el random forest", f"{int((bosque > boosting).sum())} de 20")
fila("Mayor ventaja del random forest", f"{(bosque - boosting).max():+.3f}")
fila("Mayor ventaja del gradient boosting", f"{(boosting - bosque).max():+.3f}")
print()
fila('Acierto de decir siempre "no firma"', f"{np.mean(referencia):.1%}", "la referencia que hay que batir")
