# Sesión 3 · Se la enseñamos a alguien

En la sesión 1 serviste cuatro modelos. En la sesión 2 pusiste un LLM a trabajar con tus datos y con tus modelos. Hoy pasa lo que pasa siempre después: alguien que no eres tú usa la herramienta.

## La herramienta

`app.py` es el **Radar de leads**: carga una hoja de leads, le pone a cada uno su probabilidad de firmar, enseña la precisión del modelo y trae un simulador de "qué pasaría si".

Se la pedimos a un LLM con tres frases. Funciona, se ve bien y no da errores. No la hemos leído.

```sh
streamlit run session3/app.py
```

Necesita lo mismo que las sesiones anteriores: el CSV limpio y el clasificador que genera `pre_class/1_classical_models.ipynb`. No necesita la clave de OpenAI.

## La historia

Se la enseñamos a Marta, de Finanzas. No es una revisión ni una entrega: es una compañera que la prueba. Trae su propia hoja, `data/canadata_holdout.csv`: 100 leads que venían aparte en el repo desde el primer día y que ningún ejercicio ha usado. Ella sabe cómo acabó cada uno.

Marta hace cuatro cosas normales, y con cada una algo no cuadra:

1. Sube su hoja.
2. Cuenta sus leads.
3. Pregunta si la herramienta suele acertar.
4. Juega con un lead en el simulador.

En cada escena el orden es el mismo: qué pasa, dónde miraríamos, y qué no le contamos al LLM cuando le pedimos la herramienta.

## Los ficheros

| Fichero | Qué es |
|---|---|
| `app.py` | La herramienta tal como salió. |
| `app_final.py` | La misma al final del día. Busca `CAMBIO` para ver qué cambió y por qué. Si vas a seguir la clase, déjala para después: destripa las cuatro escenas. |
| `limpieza.py` | Las reglas de limpieza del notebook de pre-clase, en un fichero para poder usarlas desde la app. |

Para ver el final, después de clase:

```sh
streamlit run session3/app_final.py
```

## Para llevarte

Las preguntas de Marta valen para cualquier herramienta que construyas con un LLM:

- ¿Ha leído bien mis datos?
- ¿Acierta con casos que no conocía?
- ¿Sabe de lo que habla en esta zona?

Enséñale la tuya a alguien antes de darla por buena.
