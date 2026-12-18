# ============================================================
# Caso 10 · El texto "False" es verdadero
# ============================================================
#
# QUÉ PASA
#   La columna `demo_requested` llega del CRM con "True",
#   "False", "yes", "no", "N", "0". Pandas la lee como texto.
#   Alguien escribe `.astype(bool)` para arreglarla, y en
#   Python cualquier texto que no esté vacío es verdadero.
#   También "False". Todos los leads pasan a haber pedido demo.
#
# CÓMO SE NOTA
#   No da error. Se nota al contar: todos los valores son
#   iguales. Un total redondo (728 de 728) es para desconfiar.
#
# QUÉ HACER
#   Mira los valores distintos de la columna antes de
#   convertirla (`value_counts`). Convierte con una lista
#   explícita de lo que significa "sí". Y cuenta después.
#
#   python casos/caso_10_texto_que_no_es_booleano.py
# ============================================================

from comun import cabecera, fila, leads_crudos

SI = {"true", "yes", "y", "1", "sí", "si"}

crudo = leads_crudos()
columna = crudo["demo_requested"]

mal = columna.astype(bool)
bien = columna.astype(str).str.strip().str.lower().isin(SI)

cabecera('Caso 10 · El texto "False" es verdadero')
print("  Lo que hay en la columna tal como llega:")
for valor, veces in columna.value_counts().items():
    fila(repr(valor), veces)
print()
print(f'  En Python, bool("False") vale {bool("False")}.')
print()
print("  Leads que pidieron demo, de 728")
fila("Con .astype(bool)", int(mal.sum()), "todos")
fila("Con una lista explícita de síes", int(bien.sum()))
print()
print("  Qué firma cada grupo, según cómo leas la columna")
firmo = crudo["converted"]
fila("Con demo, lectura correcta", f"{firmo[bien].mean():.0%}", f"de {int(bien.sum())}")
fila("Sin demo, lectura correcta", f"{firmo[~bien].mean():.0%}", f"de {int((~bien).sum())}")
fila("Con demo, con .astype(bool)", f"{firmo[mal].mean():.0%}", f"de {int(mal.sum())}")
fila("Sin demo, con .astype(bool)", "no hay", "la columna ya no distingue nada")
