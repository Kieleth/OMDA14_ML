# ============================================================
# Caso 5 · El modelo que se sabe el examen de memoria
# ============================================================
#
# QUÉ PASA
#   Un modelo con libertad suficiente se aprende los leads de
#   entrenamiento uno a uno, con su ruido. Acierta el 100 % de
#   lo que ya ha visto y falla con lo nuevo. Eso es sobreajuste.
#   Si además mides el acierto sobre los mismos leads con los
#   que entrenaste, el número que enseñas es el del examen que
#   el modelo ya tenía resuelto.
#
# CÓMO SE NOTA
#   Mucha distancia entre el acierto en entrenamiento y el
#   acierto en prueba. Al dar más libertad al modelo, el de
#   entrenamiento sigue subiendo y el de prueba se para o baja.
#
# QUÉ HACER
#   Mide siempre con leads que el modelo no haya visto. Mira
#   los dos números juntos, nunca sólo el de entrenamiento.
#   Quita libertad: menos profundidad, más leads por hoja,
#   menos variables. Quédate con el punto donde la prueba deja
#   de mejorar.
#
#   python casos/caso_05_sobreajuste.py
# ============================================================

from sklearn.tree import DecisionTreeClassifier

from comun import cabecera, leads, matriz, partir

df = leads()
y = df["converted"].astype(int)
entreno, prueba = partir(df)
X = matriz(df)

cabecera("Caso 5 · El modelo que se sabe el examen de memoria")
print("  Un árbol de decisión, cada vez con más profundidad permitida.")
print()
print(f"  {'profundidad':<14}{'hojas':>7}{'acierto entreno':>18}{'acierto prueba':>17}")

for profundidad in [1, 2, 3, 4, 6, 8, 12, None]:
    arbol = DecisionTreeClassifier(max_depth=profundidad, random_state=0).fit(X.loc[entreno], y[entreno])
    acierto_entreno = arbol.score(X.loc[entreno], y[entreno])
    acierto_prueba = arbol.score(X.loc[prueba], y[prueba])
    nombre = "sin límite" if profundidad is None else str(profundidad)
    print(f"  {nombre:<14}{arbol.get_n_leaves():>7}{acierto_entreno:>18.1%}{acierto_prueba:>17.1%}")

print()
print(f'  Referencia: decir siempre "no firma" acierta el {1 - y[prueba].mean():.1%} de la prueba.')
