# Casos · Doce tropiezos habituales con datos

Doce situaciones que aparecen en casi cualquier proyecto de datos, reproducidas con los leads de Cañadata. Cada caso es un script corto: enseña el número que engaña, el número real y qué cambiar.

## Cómo usarlos

Desde la raíz del repositorio, con el entorno del taller activado:

```sh
python casos/caso_01_fuga_por_imputacion.py
```

No hace falta clave de OpenAI ni haber ejecutado nada antes. Los scripts sólo leen `data/canadata_leads.csv` y tardan unos segundos.

Para cada caso: abre el script, lee la cabecera (qué pasa, cómo se nota, qué hacer), ejecútalo y mira los números. Luego cambia algo y vuelve a ejecutarlo. Si te ayudas de un LLM, pásale el script entero y pídele que te explique por qué el primer número engaña. Después comprueba lo que te diga cambiando el código.

## Los doce

| Caso | El tropiezo | Lo que sale con Cañadata |
|---|---|---|
| 1 | Rellenar huecos mirando la respuesta | AUC de 0.930 en la prueba. Con leads nuevos, 0.849. |
| 2 | Una columna que sólo existe después | Con `converted_within_days`, el AUC pasa de 0.839 a 0.999. |
| 3 | Acertar el 92 % sin encontrar nada | Decir siempre "no" acierta el 92.4 % y encuentra 0 contratos grandes de 53. |
| 4 | Demasiadas columnas para tan pocos leads | Con 1000 columnas de ruido, el AUC de vecinos cercanos baja de 0.800 a 0.577. |
| 5 | El modelo que se sabe el examen de memoria | Árbol sin límite: 100.0 % en entrenamiento, 68.6 % en prueba. Con profundidad 3, 76.4 %. |
| 6 | Un número sin margen ni referencia | El mismo modelo da un AUC entre 0.758 y 0.872 según cómo partas los datos. |
| 7 | Predecir el futuro habiendo visto el futuro | Error de 3.6 leads por semana con la prueba al azar, 4.4 con el futuro de verdad. Prevé 93 leads y entran 150. |
| 8 | Sacar variables de una fecha | El día de la semana y el mes bajan el error de 1.207 a 1.111. El suelo está en 1.079. |
| 9 | Agrupar primero, predecir después | El grupo solo da un AUC de 0.761. Añadido a las columnas, de 0.843 a 0.848. Con los números de grupo cambiados, 0.275. |
| 10 | El texto "False" es verdadero | `.astype(bool)` dice que 728 de 728 leads pidieron demo. Fueron 475. |
| 11 | Tres filas que esconden una relación | Correlación entre tamaño e importe: 0.005. Sin tres filas, 0.593. |
| 12 | El modelo contesta aunque no sepa | Un 58 % que se apoya en 6 leads de entrenamiento. |

## Por familias

- **La respuesta se cuela en los datos**: casos 1 y 2, y el segundo tropiezo del 9.
- **Medir mal**: casos 3, 5, 6 y 7.
- **Los datos no son lo que parecen**: casos 10 y 11.
- **Más columnas y más pasos**: casos 4, 8 y 9.
- **Usar el modelo donde no ha visto nada**: caso 12.

## Letra pequeña

- Son 697 leads. Con tan pocos, los números bailan: es justo lo que cuenta el caso 6.
- El caso 1 borra datos a propósito y el caso 4 añade columnas de ruido. Está dicho en cada script.
- Los números de la tabla salen de un ordenador concreto (pandas 3.1, scikit-learn 1.10). En el tuyo pueden cambiar algo. Si cambia la conclusión de un caso, merece la pena mirar por qué.
- `comun.py` carga y prepara los datos para todos los casos. `limpieza.py` es la función de limpieza del notebook de pre-clase.
