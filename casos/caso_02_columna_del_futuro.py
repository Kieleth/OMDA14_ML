# ============================================================
# Caso 2 · Una columna que sólo existe después
# ============================================================
#
# QUÉ PASA
#   `converted_within_days` dice cuántos días tardó el lead en
#   firmar. Sólo tiene valor cuando el lead ya ha firmado. Si
#   entra en el modelo, el modelo no predice: lee el resultado.
#
# CÓMO SE NOTA
#   Un AUC cerca de 1,0. Una sola variable se lleva casi toda
#   la importancia. Y la columna está vacía justo en una de las
#   dos clases.
#
# QUÉ HACER
#   Para cada columna, pregunta cuándo se rellena en el CRM. Si
#   se rellena después de saber el resultado, fuera. Pasa lo
#   mismo con "motivo de pérdida", "fecha de cierre" o "número
#   de factura".
#
#   python casos/caso_02_columna_del_futuro.py
# ============================================================

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from comun import cabecera, fila, leads, matriz, partir

df = leads()
y = df["converted"].astype(int)
entreno, prueba = partir(df)

X_limpia = matriz(df)
# Alguien ve la columna con huecos, los tapa con -1 "para no perder filas" y la deja pasar.
X_con_futuro = X_limpia.assign(converted_within_days=df["converted_within_days"].fillna(-1))


def entrenar(X):
    return RandomForestClassifier(n_estimators=300, random_state=0).fit(X.loc[entreno], y[entreno])


def auc(modelo, X):
    return f"{roc_auc_score(y[prueba], modelo.predict_proba(X.loc[prueba])[:, 1]):.3f}"


modelo_limpio = entrenar(X_limpia)
modelo_con_futuro = entrenar(X_con_futuro)

cabecera("Caso 2 · Una columna que sólo existe después")
con_dato = df.groupby("converted")["converted_within_days"].count()
total = df["converted"].value_counts()
print(f"  Firmaron {total[True]} leads: {con_dato[True]} tienen `converted_within_days`.")
print(f"  No firmaron {total[False]} leads: {con_dato[False]} lo tienen.")
print()
print("  AUC sobre los 140 leads de prueba")
fila("Sin la columna", auc(modelo_limpio, X_limpia))
fila("Con la columna", auc(modelo_con_futuro, X_con_futuro), "demasiado bueno")
print()
print("  Las tres variables que más pesan en el modelo con la columna:")
peso = pd.Series(modelo_con_futuro.feature_importances_, index=X_con_futuro.columns)
for nombre, valor in peso.sort_values(ascending=False).head(3).items():
    fila(nombre, f"{valor:.0%}")
