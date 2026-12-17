# S8 · Fine-tuning de Gemini y comparación con Claude y Qwen

He ajustado Gemini 3.1 Flash-Lite para clasificar incidencias de soporte y devolver un JSON con `categoria`, `prioridad` y `respuesta`. He comparado el modelo base y el ajustado con Claude Haiku 4.5 y con los tres resultados de Qwen de la sesión 7: base, few-shot y LoRA.

La evaluación está terminada. La entrega contiene los datos, el código, las evidencias del entrenamiento y las respuestas originales de las seis condiciones. Para revisarla no hace falta volver a entrenar ni hacer nuevas consultas a las APIs.

## Por dónde empezar

1. [INFORME.md](INFORME.md): método, resultados, análisis de errores y conclusiones.
2. [resultados/comparacion_final.csv](resultados/comparacion_final.csv): tabla completa con aciertos, latencia y tokens. También está en [JSON](resultados/comparacion_final.json).
3. [evidencias/](evidencias/): detalles del entrenamiento y capturas de su finalización y del endpoint utilizado.

El archivo para entregar es `entrega-sesion-8.zip`, guardado en esta misma carpeta. Incluye estos documentos y los archivos necesarios para comprobar los resultados; no incluye claves, el `.env` personal ni el entorno Python.

## Resultados finales

He usado los mismos 30 casos de test en todas las condiciones. «Ambas etiquetas» significa acertar categoría y prioridad en el mismo caso.

| Condición | JSON válido | Categoría | Prioridad | Ambas etiquetas | Mediana de latencia |
|---|---:|---:|---:|---:|---:|
| Qwen base | 30/30 | 13/30 | 7/30 | 3/30 | 2,064 s |
| Qwen few-shot | 30/30 | 20/30 | 22/30 | 15/30 | 1,934 s |
| Qwen ajustado | 30/30 | 28/30 | 29/30 | 27/30 | 1,840 s |
| Gemini base | 30/30 | 26/30 | 30/30 | 26/30 | 1,688 s |
| Gemini ajustado | 30/30 | 26/30 | 30/30 | 26/30 | 5,445 s |
| Claude Haiku 4.5 con few-shot | 30/30 | 25/30 | 30/30 | 25/30 | 1,051 s |

Todas las respuestas cumplieron también el esquema JSON. Las métricas se han recalculado con el validador de S7 y no hubo errores de ejecución en las 90 consultas nuevas.

Qwen ajustado obtuvo el mejor acierto conjunto, con 27/30. Gemini ajustado empató con el base en clasificación, aunque generó respuestas más cortas y tardó más. Para esta tarea elegiría Gemini base si quisiera usar un servicio alojado, y Qwen ajustado si priorizara la ejecución local y el control del modelo. Claude fue el más rápido en esta prueba. Con solo 30 casos, estas diferencias no permiten afirmar que un modelo sea mejor en general.

## Datos y comparación

He reutilizado los **240 ejemplos de entrenamiento, 30 de validación y 30 de test final** de S7. Son datos sintéticos: las 240 filas de entrenamiento proceden de 40 situaciones con seis variantes de prefijo, por lo que no son 240 situaciones independientes.

`convertir_datos.py` transforma los ejemplos al formato JSONL de Gemini con `contents` y `parts`. La correspondencia con los IDs originales está en [relacion_ids.jsonl](relacion_ids.jsonl), y las comprobaciones de conversión en [conversion_verificada.json](conversion_verificada.json). El test se mantiene separado del entrenamiento y de los ejemplos del prompt.

Los resultados de Qwen se reutilizan porque no he cambiado los datos ni su configuración. Para Claude he utilizado el prompt de S7 y los cuatro ejemplos de entrenamiento seleccionados allí: `TR-001`, `TR-061`, `TR-121` y `TR-181`. El prompt, los ejemplos y los hashes de los datos están en [referencia_s7/](referencia_s7/).

Gemini base y ajustado reciben las mismas instrucciones y usan temperatura 0, un candidato, un máximo de 180 tokens de salida y `thinkingLevel=MINIMAL`. Claude usa temperatura 0 y un máximo de 180 tokens. Qwen conserva su configuración de S7: generación greedy, máximo de 180 tokens y thinking desactivado.

En todas las condiciones se pide el JSON como texto. No he usado JSON mode, herramientas que impongan el formato, reparación de respuestas ni reintentos correctores. El validador mide por separado JSON válido, esquema, categoría y prioridad. Cada porcentaje se calcula sobre los 30 casos, manteniendo las respuestas no interpretables como errores. No he modificado el protocolo a partir de los resultados del test.

## Entrenamiento de Gemini

He realizado un ajuste supervisado de `gemini-3.1-flash-lite` en un proyecto personal de Google Cloud. El entrenamiento terminó sin errores el 13/12/2026 a las 01:08:30, hora de Madrid.

- Datos: 240 ejemplos de entrenamiento y 30 de validación.
- Tokens del conjunto de entrenamiento: 60.286.
- Épocas: 3.
- Multiplicador de la tasa de aprendizaje: 2; tamaño del adaptador: 4.
- Región de entrenamiento: `us-central1`.
- Región de inferencia: `us`.
- Modelo evaluado: versión 1, punto de control 4, el predeterminado del ajuste.

Los identificadores del proyecto, trabajo y endpoint están en [.env.example](.env.example) y [evidencias/entrenamiento.json](evidencias/entrenamiento.json). El identificador del modelo resultante y el resto de detalles están en el informe. Las capturas muestran el [entrenamiento finalizado](evidencias/entrenamiento-finalizado.png) y el [endpoint con el punto de control 4](evidencias/endpoint-punto-control-4.png).

El entrenamiento se hizo desde la consola de Google Cloud. `evaluar.py` consulta los modelos ya disponibles; no crea recursos ni vuelve a entrenar.

## Tokens, latencia y coste

Los tokens y la latencia de cada condición están en la tabla final. Qwen se ejecutó en el Mac con MPS; Gemini en Google Cloud y Claude mediante la API de Anthropic. Las llamadas remotas incluyen tiempo de red y no se realizaron a la vez, así que las latencias describen esta ejecución concreta.

El entrenamiento de Gemini figura con **0,49 EUR antes de ahorros** en el informe de facturación consultado. La vista con ahorros mostraba una compensación y un importe neto de cero para ese intervalo; no se ha identificado la promoción concreta. Lo he documentado por separado del coste de hacer predicciones.

Las APIs devolvieron los tokens utilizados, pero no el importe facturado de cada consulta. Por eso el coste de inferencia se conserva como `null` en JSON y vacío en CSV, no como cero. Tampoco he medido electricidad ni amortización del Mac. Los importes de inferencia quedan pendientes de contrastar con la facturación de los proveedores.

## Dónde están los archivos

| Ruta | Contenido |
|---|---|
| `convertir_datos.py` | Conversor y comprobaciones de los datos |
| `datos_originales/` | Train, validación y test utilizados |
| `para_subir/` | Train y validación en formato Gemini |
| `evaluacion_reservada/` | Test convertido, separado de los archivos de entrenamiento |
| `referencia_s7/` | Datos, prompt, validador, configuración y resultados Qwen de S7 |
| `evaluar.py` | Comprobación local y consultas por condición |
| `resultados/gemini_base/`, `resultados/gemini_ajustado/`, `resultados/claude/` | Respuestas originales, uso de tokens, valoraciones y solicitudes guardadas |
| `resultados/comparacion_final.csv` y `.json` | Tabla final de seis condiciones, con tokens y acierto conjunto |
| `resultados/comparacion.csv` y `.json` | Resumen básico que genera el evaluador |
| `resultados/errores_clasificacion.csv` | Casos en los que falla alguna etiqueta |
| `resultados/auditoria_final.json` | Verificación de los resultados y del protocolo |
| `test_limites.py` | Pruebas con respuestas simuladas, sin llamadas a proveedores |
| `preparar_entrega.py` | Regeneración local del informe, tablas y ZIP |
| `MANIFIESTO_SHA256.json` | Huellas de los archivos incluidos en la entrega |

## Revisar la entrega sin nuevas consultas

Los comandos se ejecutan desde la carpeta que contiene este README. En el equipo utilizado ya está preparado el entorno `.venv`:

```bash
.venv/bin/python evaluar.py
.venv/bin/python -m unittest test_limites -v
```

El primer comando comprueba datos y resultados y actualiza el resumen básico. El segundo comprueba los límites de ejecución con respuestas simuladas. Ninguno consulta los modelos ni necesita claves API.

Para preparar un entorno en otro equipo:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

La instalación descarga las dependencias, pero no realiza consultas a los modelos. El código utiliza `fcntl` para el bloqueo de ejecuciones, por lo que está preparado para macOS y Linux.

## Cómo realicé las consultas

Esta configuración solo es necesaria para consultar las APIs; no hace falta para revisar los resultados entregados.

He guardado la configuración local en `.env`, a partir de `.env.example`. Para Google he usado las credenciales de aplicación y he asociado el proyecto con:

```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project ai-engineering-sesion-8-517520
```

Para Claude, el archivo `.env` contiene `ANTHROPIC_API_KEY` y el modelo `claude-haiku-4-5-20251001`. Las credenciales personales no se incluyen en la entrega.

Primero ejecuté un caso por condición con `--max-nuevas 1` y después continué con el resto. Ese caso está incluido en los 30; no es una consulta adicional. Los comandos de evaluación fueron:

```bash
.venv/bin/python evaluar.py --condicion gemini_base --ejecutar
.venv/bin/python evaluar.py --condicion gemini_ajustado --ejecutar
.venv/bin/python evaluar.py --condicion claude --ejecutar
```

Estos comandos pueden consumir API si faltan casos por ejecutar. Las tres condiciones ya están completas, por lo que no hay que volver a lanzarlos para entregar el trabajo.

Cada condición tiene un máximo de 30 intentos, registrados antes de enviar la petición. El script omite los intentos guardados, no reintenta automáticamente y se detiene si falla la conexión. Un bloqueo impide ejecutar dos procesos de la misma condición en la misma carpeta. Esta protección depende de conservar los registros: borrar resultados o usar copias independientes permite nuevos intentos. El límite de consultas no es un límite de gasto en euros.

## Actualizar el informe y el ZIP

Para reconstruir la entrega a partir de las respuestas guardadas:

```bash
.venv/bin/python preparar_entrega.py
```

Este comando no usa la red. Comprueba los 30 casos por condición, recalcula las valoraciones y genera el informe, las tablas, el manifiesto y `entrega-sesion-8.zip`. El README se mantiene como documento independiente: si se modifica, la nueva versión se incorpora al regenerar el ZIP.

## Límites

El conjunto es pequeño y sintético. Las métricas evalúan el formato y las etiquetas, pero no la veracidad ni la utilidad del texto de soporte. En el informe señalo ejemplos de respuestas con afirmaciones no respaldadas por la información disponible. No he cambiado las etiquetas originales después de ver las predicciones. No he realizado la ampliación opcional con salidas estructuradas.

## Referencias

- [Preparación de datos para Gemini](https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/supervised-tuning/prepare-data).
- [Uso del modelo ajustado](https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/supervised-tuning/use).
- [API Messages de Claude](https://platform.claude.com/docs/en/api/messages/create).
