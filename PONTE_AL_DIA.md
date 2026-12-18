# Ponte al día · de aquí a enero

La sesión 3 pasa a enero. La fecha la confirma Luis por el chat de la edición.

Hasta entonces da tiempo a llegar con las dos primeras sesiones entendidas, hayas venido a las dos, a una o a ninguna. Aquí tienes cómo hacerlo. La idea de fondo es que **el código lo escribe tu LLM**. Lo tuyo es saber qué pedirle y comprobar lo que te devuelve.

Lo mínimo para enero son las secciones 1 a 4. Los retos de la sección 6 son para jugar.

---

## 1 · Cómo se trabaja: tú diriges, tu LLM teclea

Cada ejercicio es un archivo `paso_N.py` con huecos. Encima de cada hueco vienen tres cosas: una **PREGUNTA** para pensar antes de rellenarlo, una **pista** y una **COMPROBACIÓN** para saber después si está bien.

Con tu LLM, el que uses (ChatGPT, Claude, Copilot):

1. Abre el archivo del ejercicio, copia todo el contenido y pégaselo.
2. Pídele esto:

   > Estoy haciendo un taller de ML. Este es el archivo de un ejercicio con huecos. Vamos con el HUECO 1. Antes de darme la solución, explícame con palabras sencillas qué hace el código de alrededor y qué contestarías tú a la PREGUNTA. Después dame la línea que falta y dime qué tengo que ver en pantalla para saber que está bien.

3. Rellena el hueco, guarda y recarga la app del ejercicio (en las secciones 3 y 4 está cómo lanzarla).
4. Haz tú la COMPROBACIÓN. Tu LLM no ve tu pantalla, así que lo que salga ahí lo juzgas tú.
5. Si falla, pégale el error entero, cuéntale lo que ves y repite.

Tres reglas:

- **Que te lo explique antes de aceptarlo.** En enero seguimos desde este punto, y lo que vale es lo que hayas entendido.
- **La comprobación es tuya.** Algunos huecos mal rellenados no dan error, sólo enseñan un número equivocado.
- **Apuesta antes de mirar.** Muchas preguntas te piden apuntar tu número antes de ver el del modelo. Hazlo, que es ahí donde se aprende.

Las soluciones están en el repositorio. `session1/reference_code/dashboard_v1.py` y `session2/reference_code/dashboard_v2.py` tienen todos los huecos resueltos. Son para comparar con tu versión cuando la tengas.

---

## 2 · Por dónde empiezas

**Si no tienes nada instalado.** Abre [`PRE_CLASS_CHECKLIST.md`](PRE_CLASS_CHECKLIST.md) y síguelo de arriba abajo. No necesitas otra lista. Con ella instalas, creas el entorno y entrenas los cuatro modelos con un notebook. Cuando `python setup_check.py --skip-api` salga bien, sigue con el paso siguiente.

**Si tienes el entorno y te falta el material.** En la carpeta del proyecto:

```sh
conda activate omda14_ml
git fetch
git checkout session-2
```

La rama `session-2` trae las dos sesiones (`session1/` y `session2/`) y las presentaciones en `presentacion/`. Si git protesta, mira [`ACTUALIZAR.md`](ACTUALIZAR.md).

**Si viniste a clase.** Ve a las secciones 3 y 4 y comprueba que sabes contestar a las preguntas. Después, los retos.

**La clave de OpenAI.** La sesión 1 y el reto de los doce casos (reto 1, en la sección 6) funcionan sin clave. La sesión 2 sí la necesita, guardada en un archivo `.env` en la raíz del proyecto. Si no la tienes, pídesela a Luis por el chat de la edición.

---

## 3 · Sesión 1 · Cuatro modelos, servidos en una app

El notebook de pre-clase entrena cuatro modelos con los leads de Cañadata (el caso está en [`ENUNCIADO.md`](ENUNCIADO.md)). En la sesión 1 los pones a funcionar en una app de Streamlit, de uno en uno. No hace falta clave.

| Ejercicio | Qué añades | Huecos |
|---|---|---|
| `session1/exercises/paso_1.py` | El clasificador: la probabilidad de que un lead firme | 2 |
| `session1/exercises/paso_2.py` | El regresor (importe del contrato) y el clustering (tipo de lead) | 4 |
| `session1/exercises/paso_3.py` | La serie temporal: conversiones por mes y su previsión | 6 |

El primero se lanza así:

```sh
streamlit run session1/exercises/paso_1.py
```

Los otros dos se lanzan igual, cambiando el nombre del archivo.

La presentación de la sesión es `presentacion/sesion-1.html` y se abre en el navegador.

### Asegúrate de que entiendes esto

Lo entiendes si sabes contestar a cada pregunta sin mirar el código. Para comprobar tu respuesta, pregúntasela a tu LLM con el archivo del ejercicio delante.

1. **El archivo `.pkl` guarda algo más que el modelo.** Lleva también la lista de columnas con las que aprendió. *¿Para qué se guardó esa lista?*
2. **Un lead tiene 10 campos y el modelo espera 25 columnas.** *¿De dónde salen las otras 15? ¿Qué le pasa a un lead de un país que el modelo no vio al entrenar?*
3. **El clasificador devuelve una probabilidad.** *¿Por qué es más útil que un sí o un no?*
4. **El regresor aprendió el logaritmo del importe.** *¿Qué número ves en pantalla si se te olvida deshacerlo? ¿Por qué se entrenó así?*
5. **KMeans mide distancias, así que hay que escalar igual que al entrenar.** Además, el cluster que devuelve es sólo un número y el nombre se lo pones tú. *¿Qué pasa si le das el tamaño de la empresa sin escalar?*
6. **Una previsión viene con su banda.** *¿La banda es más ancha a 12 meses que a 1? ¿Por qué?*
7. **Por qué una app y no un notebook.** Quien va a usar esto sabe de Excel, no de xgboost. *¿A quién de tu empresa se lo enseñarías, y qué necesitaría ver?*

---

## 4 · Sesión 2 · El LLM, en tres niveles

Ahora entra un LLM en la app, con los mismos datos y los mismos modelos, y en cada ejercicio tiene más cosas a mano. Ojo: no es tu LLM de la sección 1. Es otro, al que la app llama por su cuenta con la clave de OpenAI. Por eso aquí sí hace falta la clave.

| Ejercicio | El LLM hace de | Huecos |
|---|---|---|
| `session2/exercises/paso_4.py` | Lector: lee la nota del comercial y pone un número de 0 a 100 | 3 |
| `session2/exercises/paso_5.py` | Analista: escribe el código pandas que contesta a tu pregunta | 4 |
| `session2/exercises/paso_6.py` | Operador: escribe código que usa tus cuatro modelos | 2 |

El primero se lanza así:

```sh
streamlit run session2/exercises/paso_4.py
```

Los otros dos se lanzan igual, cambiando el nombre del archivo.

Mientras quede un hueco sin rellenar, la app enseña un aviso amarillo, "HUECO n pendiente", y se para ahí. Así sabes por dónde vas. Tienes más detalle en `session2/README.md`. La presentación es `presentacion/sesion-2.html`.

### Asegúrate de que entiendes esto

1. **El prompt es todo lo que el LLM sabe del lead.** Tiene tres partes: rol, tarea y formato. *Si en pantalla ves `{description}` con sus llaves, ¿qué ha leído el LLM?*
2. **El LLM y el clasificador leen cosas distintas.** El LLM lee la nota del comercial. El clasificador, 10 columnas del CRM. *¿Qué sabe cada uno que el otro no sabe?*
3. **Para contar, el LLM no da la respuesta, escribe el código que la calcula.** El número sale de tus datos, no de su cabeza. *¿Cómo compruebas que el número es correcto?*
4. **El LLM no ve tus datos.** Sólo sabe lo que el prompt le cuenta de las columnas. *¿Cómo sabe que Alemania se escribe `DE`? Si filtra por `'Alemania'`, ¿sale un error o un número?*
5. **Ejecutar código escrito por un LLM tiene un riesgo.** En tu ordenador, con datos que conoces, vale. *¿Por qué en producción no se hace así?*
6. **Para predecir, el LLM usa tus modelos.** Y sólo puede usar lo que le pones a mano. *Si le dices que tiene un clasificador y no se lo das, ¿qué pasa al ejecutar?*
7. **La misma pregunta, con modelos y sin ellos, da respuestas distintas.** *Si le pides una probabilidad a un LLM que no tiene clasificador, ¿qué hace: dice que no puede, se la inventa o contesta a otra cosa?*

---

## 5 · Qué viene en enero

La sesión 3 es la última. El LLM deja de escribir código y pasa a elegir entre funciones que has definido tú, que es como se hace en producción. Después vemos cómo pasarle todo esto a un compañero que no tiene terminal, y cuándo toca reentrenar un modelo.

El material ya está en la rama `session-3`. Lo abrimos juntos en clase, no hace falta que lo mires antes.

---

## 6 · Retos de Navidad

Son opcionales y se hacen con tu LLM al lado. Elige los que te apetezcan.

### Sin clave

**Reto 1 · Apuesta antes de mirar.** Son doce tropiezos habituales en proyectos de datos, reproducidos con Cañadata: fugas de información, clases desbalanceadas, sobreajuste, series temporales, valores raros.

```sh
git fetch
git checkout session-3-casos
python casos/caso_01_fuga_por_imputacion.py
```

Esa rama lo trae todo, también las sesiones 1 y 2, así que puedes quedarte en ella para los demás retos.

Abre `casos/README.md`. En cada caso, lee el título, apuesta qué número va a salir y ejecútalo. Pista: en el caso 11, tres filas de 697 cambian la respuesta.

**Reto 2 · El lead que cambia de opinión.** En `paso_1`, añade un control para cambiar el número de reuniones del lead y volver a predecir. ¿Cómo se mueve la probabilidad? Pista: viene descrito al final de la app, en "Si te quedas con ganas".

**Reto 3 · Ponle nombre al cluster.** En `paso_2` el cluster es un 0, un 1 o un 2. Haz que la app diga `quick_mover`, `strategic` o `tire_kicker`. Pista: cada lead trae su arquetipo en la columna `lead_segment_truth`. Mira cuál es el más frecuente dentro de cada cluster.

**Reto 4 · Enséñaselo a alguien.** Abre la app delante de alguien que no trabaje con datos y déjale tocar. Apunta la primera pregunta que te haga y tráela en enero.

### Con clave

**Reto 5 · El lead sin nota.** En `paso_4`, busca el lead `L0379`. Su descripción es "(no notes)". ¿Qué número le pone el LLM? ¿Debería ponerle alguno?

**Reto 6 · Rompe el prompt a propósito.** En `paso_4`, en el HUECO 1, quita la letra `f` que va justo delante de las comillas del prompt y mira la respuesta literal del LLM. Contesta a lo que le llega, que no es lo que tú querías mandarle.

**Reto 7 · Pregúntale a tus propios datos.** `session2/ask_my_data.py` es el analista de `paso_5` sin Streamlit. Cambia dos variables (`csv_path` y `column_hints`) y hazle preguntas en español a un CSV tuyo. Pista: pídele a tu LLM que te escriba `column_hints` a partir de las primeras filas.

**Reto 8 · Los valores por defecto mandan.** En `paso_6`, pregunta por la probabilidad de "una fintech de 200 empleados con 4 reuniones". Luego añade "con el decisor contactado y 6 reuniones". ¿Cuánto de la respuesta viene de tu lead y cuánto de lo que el código rellenó por su cuenta?

### Para quien quiera más

**Reto 9 · Que se corrija solo.** En `paso_5`, cuando el código falle, haz que se vuelva a llamar al LLM con el mensaje de error para que lo arregle. Dos intentos como mucho.

**Reto 10 · Funciones cerradas.** En vez de dejar que el LLM escriba código, dale dos funciones con nombre, `predict_conversion(lead)` y `forecast(meses)`, y que sólo elija cuál llamar. Es lo que haremos en enero, así que quien lo intente llega con ventaja.

**Reto 11 · Tu caso 13.** Piensa en un tropiezo con datos de tu trabajo. Escríbelo con el formato de los doce (qué pasa, cómo se nota, qué hacer) y tráelo.

---

## 7 · Qué traer en enero

- El entorno funcionando: `python setup_check.py` sin errores (añade `--skip-api` si todavía no tienes la clave).
- Los seis ejercicios ejecutados al menos una vez, con sus comprobaciones hechas.
- Si hiciste el reto 4, la pregunta que te hicieron al ver la app.
- Una regla de tu negocio que no esté en ningún dato. Por ejemplo: "si el lead viene de un partner, vale más". La usaremos en clase.
- Si hiciste el reto 1, el caso que más te haya sorprendido.

---

## 8 · Si te atascas

- **Un error raro al lanzar Streamlit.** Comprueba primero que el entorno está activado: `conda activate omda14_ml`, y vuelve a lanzar.
- **"HUECO n pendiente" en amarillo.** Es el hueco que te toca rellenar, no un fallo.
- **"Falta data/canadata_leads_clean.csv" o falta un `.pkl`.** Ejecuta entero el notebook `pre_class/1_classical_models.ipynb`.
- **Cambias el código y la app no cambia.** Pulsa `R` en la app.
- **Git protesta al cambiar de rama.** Mira [`ACTUALIZAR.md`](ACTUALIZAR.md).
- **Cualquier otra cosa.** Mira [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

Si sigues atascado, escribe a Luis por el chat de la edición con tres cosas: la salida completa de `python setup_check.py`, tu sistema operativo y lo que has probado.
