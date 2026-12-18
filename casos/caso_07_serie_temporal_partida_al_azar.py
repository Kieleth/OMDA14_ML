# ============================================================
# Caso 7 · Predecir el futuro habiendo visto el futuro
# ============================================================
#
# QUÉ PASA
#   Quieres prever cuántos leads entran cada semana. Partes las
#   semanas al azar, 80 % para entrenar y 20 % para comprobar,
#   como en cualquier otro modelo. Pero así el modelo entrena
#   con semanas de antes y de después de cada semana de prueba.
#   Sólo tiene que rellenar huecos entre vecinas. En la vida
#   real no hay semanas de después: hay que predecir a partir
#   del último dato.
#
# CÓMO SE NOTA
#   El error en tu prueba es bajo y, al usar el modelo, las
#   previsiones se quedan cortas o largas en cuanto la serie
#   cambia de nivel.
#
# QUÉ HACER
#   En series temporales, la prueba es siempre el final: entrena
#   hasta una fecha y comprueba con lo que viene después. Si
#   quieres varias pruebas, mueve la fecha de corte hacia
#   adelante (`TimeSeriesSplit` en scikit-learn). Y compara con
#   una previsión tonta, como la media de lo anterior.
#
#   python casos/caso_07_serie_temporal_partida_al_azar.py
# ============================================================

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from comun import cabecera, fila, leads

df = leads()

# Leads que entran cada semana. La última semana de 2025 está incompleta: fuera.
semanas = df.set_index("signup_date").resample("W").size().rename("leads").to_frame().iloc[:-1]
semanas["semana_del_año"] = semanas.index.isocalendar().week.astype(int).values
semanas["numero_de_semana"] = np.arange(len(semanas))
VARIABLES = ["semana_del_año", "numero_de_semana"]
ULTIMAS = 13  # un trimestre


def error(entreno, prueba):
    modelo = RandomForestRegressor(n_estimators=300, random_state=0)
    modelo.fit(semanas.loc[entreno, VARIABLES], semanas.loc[entreno, "leads"])
    prevision = modelo.predict(semanas.loc[prueba, VARIABLES])
    return mean_absolute_error(semanas.loc[prueba, "leads"], prevision), prevision.sum()


# MAL: 13 semanas de prueba elegidas al azar.
entreno_azar, prueba_azar = train_test_split(semanas.index, test_size=ULTIMAS, random_state=0)
error_azar, _ = error(entreno_azar, prueba_azar)

# BIEN: las 13 últimas semanas, que el modelo no ha podido ver.
entreno_tiempo, prueba_tiempo = semanas.index[:-ULTIMAS], semanas.index[-ULTIMAS:]
error_tiempo, total_previsto = error(entreno_tiempo, prueba_tiempo)

reales = semanas.loc[prueba_tiempo, "leads"]
media_anterior = semanas.loc[entreno_tiempo, "leads"].mean()
error_media = mean_absolute_error(reales, np.full(ULTIMAS, media_anterior))

cabecera("Caso 7 · Predecir el futuro habiendo visto el futuro")
print(f"  {len(semanas)} semanas de 2024 y 2025. Media: {semanas['leads'].mean():.1f} leads por semana.")
print()
print("  Error medio, en leads por semana")
fila("Prueba con 13 semanas al azar", f"{error_azar:.1f}", "el número que enseñarías")
fila("Prueba con las 13 últimas semanas", f"{error_tiempo:.1f}", "lo que pasa al usarlo")
fila("Prever siempre la media anterior", f"{error_media:.1f}", "la previsión tonta")
print()
print("  El último trimestre entero")
fila("Leads que entraron", int(reales.sum()))
fila("Leads que previó el modelo", round(total_previsto))
