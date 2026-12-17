# Sesión 2 · El LLM, en tres niveles

Ayer serviste cuatro modelos entrenados. Hoy entra el LLM, sobre los mismos datos y los mismos modelos, con cada vez más cosas a mano.

## Orden

1. `exercises/paso_4.py`. El LLM solo: lee la descripción de un lead y pone un número. Al lado, el clasificador de ayer. 3 huecos.
2. `exercises/paso_5.py`. El LLM como analista: escribe el código pandas que responde a tu pregunta, y lo ejecutamos contra `df`. 4 huecos.
3. `exercises/paso_6.py`. El LLM como operador: escribe código que usa tus cuatro modelos. La misma pregunta, en analista y en operador. 2 huecos.

Cada uno se lanza con:

```sh
streamlit run session2/exercises/paso_N.py
```

Los trabajamos juntos, hueco a hueco. Cada hueco trae una PREGUNTA para razonar antes de rellenar y una COMPROBACIÓN para decidir después si el resultado tiene sentido.

## Los huecos de hoy

Están marcados con `_hueco(n, ...)`. Mientras quede uno, la app enseña un aviso amarillo, "HUECO n pendiente", y se para ahí. No es un error: te dice por dónde vas. Para encontrarlos en el editor, busca `_hueco(` con `Cmd+F` o `Ctrl+F`.

## Antes de empezar

Hoy sí hace falta la clave de OpenAI. En la raíz del proyecto, un archivo `.env` con una línea:

```
OPENAI_API_KEY=sk-...
```

Y la comprobación completa, sin `--skip-api`:

```sh
python setup_check.py
```

## Si algo falla al arrancar

| Lo que ves | Por qué | Qué hacer |
|---|---|---|
| Aviso amarillo `HUECO n pendiente` | queda ese hueco por rellenar | es lo normal: rellénalo y recarga |
| `No encuentro OPENAI_API_KEY` | no hay `.env`, o no está en la raíz | crea `.env` en la raíz con `OPENAI_API_KEY=sk-...`, sin comillas ni espacios |
| `No se pudo contactar con OpenAI` | la red, o una clave mal copiada o sin saldo | comprueba la conexión y vuelve a copiar la clave |
| `Falta data/canadata_leads_clean.csv` o `Falta session1/models/...` | la pre-clase está sin ejecutar | ejecuta `pre_class/1_classical_models.ipynb` entero |
| Cambias el código y la app no cambia | la página no se ha recargado | pulsa `R` en la app, o "Rerun" arriba a la derecha |

## Para llevarte

`ask_my_data.py` es el patrón de paso_5 sin Streamlit y sin Cañadata. Lo copias a tu proyecto, cambias dos variables (`csv_path` y `column_hints`) y preguntas a tu propio CSV desde la terminal:

```sh
python session2/ask_my_data.py
```

Pregunta en español, código pandas, resultado.

## Referencia

`reference_code/dashboard_v2.py` es la sesión entera en una sola app, con todos los huecos resueltos. La enseño al final. Si te atascas, la solución de cada hueco está ahí.
