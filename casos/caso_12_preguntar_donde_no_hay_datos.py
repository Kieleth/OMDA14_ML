# ============================================================
# Caso 12 · El modelo contesta aunque no sepa
# ============================================================
#
# QUÉ PASA
#   Coges un lead y juegas con él: "¿y si hubiera respondido en
#   media hora?". El modelo devuelve una probabilidad con dos
#   decimales, igual de seguro que siempre. No dice que de esa
#   zona casi no ha visto leads. Un modelo no tiene forma de
#   decir "no lo sé": siempre da un número.
#
# CÓMO SE NOTA
#   No se nota en la respuesta. Se nota al contar cuántos leads
#   de entrenamiento hay cerca de lo que preguntas. Y fuera del
#   rango visto, un modelo de árboles repite el último valor que
#   conoce: le da igual 50.000 euros que 500.000.
#
# QUÉ HACER
#   Al lado de cada predicción, enseña en cuántos casos parecidos
#   se apoya. Limita los controles de un "¿qué pasaría si?" al
#   rango donde hay datos. Y no saques una conclusión de negocio
#   ("responder rápido es malo") de una zona con seis leads.
#
#   python casos/caso_12_preguntar_donde_no_hay_datos.py
# ============================================================

from sklearn.ensemble import RandomForestClassifier

from comun import cabecera, leads, matriz, partir

LEAD = "L0417"

df = leads()
y = df["converted"].astype(int)
entreno, prueba = partir(df)
X = matriz(df)
modelo = RandomForestClassifier(n_estimators=300, random_state=0).fit(X.loc[entreno], y[entreno])

lead = df[df["lead_id"] == LEAD].iloc[0]
fila_del_lead = X.loc[[lead.name]]


def probabilidad(columna, valor):
    return modelo.predict_proba(fila_del_lead.assign(**{columna: valor}))[0, 1]


cabecera("Caso 12 · El modelo contesta aunque no sepa")
print(f"  El lead: {lead['company_name']} ({LEAD}), que el modelo no vio al entrenar.")
print(f"  Respondió en {lead['response_time_hours']} horas. El modelo le da un "
      f"{probabilidad('response_time_hours', lead['response_time_hours']):.0%}.")
print()
print("  ¿Y si hubiera respondido en...?")
print()
print(f"  {'':<22}{'el modelo dice':>15}{'leads de entrenamiento en esa franja':>40}")

horas = df.loc[entreno, "response_time_hours"]
franjas = [(0, 1, 0.5), (1, 2, 1.5), (2, 4, 3), (4, 8, 6), (8, 24, 12), (24, 48, 36), (48, 10_000, 96)]
for desde, hasta, ejemplo in franjas:
    dentro = (horas >= desde) & (horas < hasta)
    apoyo = f"{int(dentro.sum())}, firmaron {int(y[entreno][dentro].sum())}"
    etiqueta = f"{ejemplo} horas"
    print(f"  {etiqueta:<22}{probabilidad('response_time_hours', ejemplo):>15.0%}{apoyo:>40}")

print()
print(f"  ¿Y si la oferta fuera más grande? La mayor que vio el modelo: "
      f"{df.loc[entreno, 'quoted_acv_eur'].max():.0f} €.")
print()
for euros in [5_000, 20_000, 50_000, 100_000, 500_000]:
    vistos = int((df.loc[entreno, "quoted_acv_eur"] >= euros).sum())
    etiqueta = f"{euros} €"
    print(f"  {etiqueta:<22}{probabilidad('quoted_acv_eur', euros):>15.0%}"
          f"{f'{vistos} leads con esa oferta o más':>40}")
