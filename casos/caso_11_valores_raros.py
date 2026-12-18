# ============================================================
# Caso 11 · Tres filas que esconden una relación
# ============================================================
#
# QUÉ PASA
#   La limpieza quita las empresas con 100.000 empleados o más.
#   Quedan tres con 99.999, que pasan el filtro por uno. Sus
#   ofertas son de 3.000 a 7.500 euros: no parecen empresas
#   enormes. 99999 suele ser lo que se teclea cuando un campo
#   es obligatorio y no se sabe el dato. Esas tres filas, de
#   697, bastan para que la media, la correlación y la escala
#   de la columna dejen de describir a las otras 694.
#
# CÓMO SE NOTA
#   La media queda muy lejos de la mediana. Una relación que
#   debería existir (empresas más grandes, ofertas más grandes)
#   sale a cero. El máximo de la columna es todo nueves, o un
#   número demasiado redondo.
#
# QUÉ HACER
#   Después de limpiar, mira el mínimo y el máximo de cada
#   columna y pregunta qué significan. Un valor que es un
#   código no es un valor: trátalo como dato que falta. Para
#   describir, usa la mediana. Para medir relaciones con
#   columnas de rango muy ancho, usa rangos (Spearman) o el
#   logaritmo.
#
#   python casos/caso_11_valores_raros.py
# ============================================================

from sklearn.preprocessing import StandardScaler

from comun import cabecera, fila, leads

df = leads()
tamano = df["company_size"]
normales = tamano < 99_999

cabecera("Caso 11 · Tres filas que esconden una relación")
print("  Las seis empresas más grandes, después de limpiar:")
print("  " + ", ".join(str(int(v)) for v in sorted(tamano)[-6:]))
print()
print(f"  {'':<44}{'las 697':>10}{'sin esas tres':>16}")


def comparar(etiqueta, funcion, formato):
    print(f"  {etiqueta:<44}{format(funcion(df), formato):>10}{format(funcion(df[normales]), formato):>16}")


comparar("Media de empleados", lambda d: d["company_size"].mean(), ".0f")
comparar("Mediana de empleados", lambda d: d["company_size"].median(), ".0f")
comparar("Correlación entre tamaño e importe", lambda d: d["company_size"].corr(d["quoted_acv_eur"]), ".3f")
comparar("La misma, con rangos (Spearman)",
         lambda d: d["company_size"].corr(d["quoted_acv_eur"], method="spearman"), ".3f")
comparar("Una desviación típica, en empleados",
         lambda d: StandardScaler().fit(d[["company_size"]]).scale_[0], ".0f")
print()
print("  Con las tres filas dentro, al escalar la columna todas las demás empresas")
print("  caben en menos de una desviación típica. Para un modelo que mide distancias,")
print("  una empresa de 11 empleados y una de 999 son la misma.")
print()
print("  Las tres filas:")
for _, lead in df[~normales].iterrows():
    fila(f"{lead['lead_id']} {lead['company_name']}", f"{lead['quoted_acv_eur']:.0f} €", "importe de la oferta")
