# Sesión 8 - Comparación de modelos abiertos y cerrados

Fecha de cierre: 17 de diciembre de 2026. Autor: Jesús Jiménez Pozo.

## Resultado y elección

En los mismos 30 casos reservados, Qwen ajustado consiguió el mejor acierto conjunto de categoría y prioridad: 27/30. Gemini base y ajustado empataron en 26/30; Claude Haiku 4.5 obtuvo 25/30. Todas las condiciones produjeron 30/30 respuestas con JSON y esquema válidos.

Para un servicio alojado elegiría Gemini base entre las alternativas probadas: igualó la calidad de clasificación del ajustado con menor latencia y sin necesitar entrenamiento adicional. Para ejecución local, control del modelo y de los datos, elegiría Qwen ajustado: logró el mejor resultado conjunto en esta muestra, aunque su prioridad falló en un caso. Claude fue la alternativa más rápida, con un acierto menos de categoría que Gemini. Estas diferencias de uno o dos casos no demuestran superioridad general.

## Datos y protocolo

Se reutilizaron exactamente los 240 ejemplos de entrenamiento, 30 de validación y 30 de test de la entrega final de la sesión 7. El conversor `convertir_datos.py` conserva el contenido y genera el formato Gemini `contents` / `parts`; `relacion_ids.jsonl` mantiene los identificadores originales. `conversion_verificada.json` y el manifiesto congelado registran los hashes. El conversor y el evaluador comprueban integridad y separación de datos. El test no se incorpora al entrenamiento ni a los ejemplos del prompt.

Se conservaron el prompt y el validador de S7. Claude recibe los cuatro ejemplos de entrenamiento congelados: TR-001, TR-061, TR-121 y TR-181. Qwen se reutiliza sin cambiar su protocolo. Los resultados se interpretan después de la evaluación, sin modificar instrucciones, etiquetas ni hiperparámetros a partir del test.

Gemini base y ajustado usan el mismo prompt y configuración: temperatura 0, máximo 180 tokens de salida, un candidato y thinking level MINIMAL. Claude usa temperatura 0 y máximo 180 tokens. Qwen usa generación greedy, máximo 180 tokens y thinking desactivado según el manifiesto de S7. Los ejemplos few-shot se añaden solo en las condiciones que los requieren.

Se pide JSON como texto: no se usa JSON mode, herramientas que impongan formato, reparación ni reintentos correctores. Las salidas originales y las respuestas de las APIs se conservan. Se recalculó la valoración de los 180 resultados con el validador original. Cada métrica usa denominador 30; un resultado no interpretable cuenta como fallo. JSON, esquema, categoría y prioridad se miden por separado. «Ambas» exige acertar las dos etiquetas.

## Tabla de seis condiciones

| Condición | JSON válido | Categoría | Prioridad | Ambas | Mediana (s) |
|---|---:|---:|---:|---:|---:|
| Qwen base | 30/30 (100.00 %) | 13/30 (43.33 %) | 7/30 (23.33 %) | 3/30 (10.00 %) | 2.064 |
| Qwen few-shot | 30/30 (100.00 %) | 20/30 (66.67 %) | 22/30 (73.33 %) | 15/30 (50.00 %) | 1.934 |
| Qwen ajustado | 30/30 (100.00 %) | 28/30 (93.33 %) | 29/30 (96.67 %) | 27/30 (90.00 %) | 1.840 |
| Gemini base | 30/30 (100.00 %) | 26/30 (86.67 %) | 30/30 (100.00 %) | 26/30 (86.67 %) | 1.688 |
| Gemini ajustado | 30/30 (100.00 %) | 26/30 (86.67 %) | 30/30 (100.00 %) | 26/30 (86.67 %) | 5.445 |
| Claude Haiku 4.5 + few-shot | 30/30 (100.00 %) | 25/30 (83.33 %) | 30/30 (100.00 %) | 25/30 (83.33 %) | 1.051 |


El esquema también fue válido en 30/30 casos en cada condición. No se registraron errores de ejecución en las 90 consultas nuevas. Todas las respuestas de Gemini terminaron con STOP y las de Claude con end_turn; no se observó truncamiento por límite de salida.

## Fine-tuning real y evidencia

El trabajo se realizó en un proyecto personal de Google Cloud, en lugar de un proyecto facilitado por el laboratorio. Esta diferencia de entorno se declara expresamente. La consola mostró ajuste supervisado finalizado sin errores el 13/12/2026 a las 01:08:30, hora de Madrid, tras crearse a las 00:43:36.

- Proyecto: `ai-engineering-sesion-8-517520` (número `40116224815`).
- Modelo base: `gemini-3.1-flash-lite`.
- Trabajo: `projects/40116224815/locations/us-central1/tuningJobs/4453152049613242368`.
- Modelo resultante: `projects/40116224815/locations/us/models/2406399944643575808@1`.
- Endpoint utilizado: `projects/40116224815/locations/us/endpoints/2293352557122158592`.
- Entrenamiento: `us-central1`; inferencia ajustada: `us`.
- Tres épocas, multiplicador de tasa de aprendizaje 2 y adaptador 4, según detalles de consola.
- Versión 1, punto de control 4, identificado como predeterminado del trabajo.
- 240 ejemplos de entrenamiento, 60.286 tokens del conjunto y 30 ejemplos de validación.
- Datos: `gs://s8-gemini-datos-jesus-20261212/train_gemini.jsonl` y `validacion_gemini.jsonl` en el mismo bucket.

`evidencias/entrenamiento.json` y la captura de finalización documentan el entrenamiento. Los 30 cuerpos de API de `resultados/gemini_ajustado/` y su protocolo documentan predicciones reales contra el endpoint ajustado. El nombre genérico devuelto por la API no sustituye al identificador de endpoint guardado en cada solicitud del protocolo.

Qwen: `Qwen/Qwen3-0.6B`, revisión `c1899de289a04d12100db370d81485cdf75e47ca`. Claude: `claude-haiku-4-5-20251001`, confirmado también en las respuestas del proveedor. Los identificadores de Google y Claude se guardan en variables de entorno; la entrega incluye `.env.example` sin secretos.

## Tokens, latencia y coste

| Condición | Tokens entrada | Tokens salida | Proveedor / hardware |
|---|---:|---:|---|
| Qwen base | 8237 | 1453 | Local: Mac, PyTorch MPS |
| Qwen few-shot | 15317 | 1208 | Local: Mac, PyTorch MPS |
| Qwen ajustado | 8237 | 1159 | Local: Mac, PyTorch MPS |
| Gemini base | 6907 | 1817 | Google Cloud, multirregión us |
| Gemini ajustado | 6907 | 935 | Google Cloud, multirregión us |
| Claude Haiku 4.5 + few-shot | 16741 | 1786 | Anthropic API directa |


Los tokens de Gemini y Claude son los contadores devueltos por sus APIs; los de Qwen proceden de las ejecuciones locales de S7. No son unidades directamente equivalentes entre proveedores, porque cambian los tokenizadores y algunas condiciones incluyen ejemplos. Claude registró cero tokens de creación y lectura de caché. Los metadatos completos de uso quedan en cada respuesta.

La latencia es la mediana de 30 solicitudes de cada condición. Google y Anthropic incluyen comunicación de red; Qwen utiliza MPS en el Mac del experimento S7. Las ejecuciones no fueron simultáneas y no se repitieron para estimar variabilidad, por lo que la comparación refleja este entorno y momento, no un benchmark universal del hardware.

El ajuste de Gemini redujo los tokens de salida de 1.817 a 935 (48,54 % menos), pero aumentó la mediana de 1,688 a 5,445 segundos (aproximadamente 3,23 veces). Menos tokens no implica por sí solo menor importe: el modelo ajustado puede tener una tarifa distinta.

**Entrenamiento:** el informe de Google mostrado por el usuario registró 0,49 EUR brutos. Otra vista, con ahorros incluidos, mostraba compensación y neto cero para el intervalo seleccionado. La promoción concreta y la factura definitiva no se verificaron. El gasto de entrenar se mantiene separado de la inferencia.

**Inferencia:** ninguna de las respuestas guardadas devuelve el importe monetario facturado. Por ello, `coste_inferencia_usd` se deja en null; no se inventa una factura ni se equiparan tarifas de base y ajustado. Tampoco se midieron electricidad ni amortización del Mac. Los 5 USD cargados en Anthropic son saldo adquirido, no el consumo de esta evaluación. Para comparar costes definitivos hay que adjuntar el desglose de facturación de cada proveedor cuando esté disponible.

## Errores y límites de la evaluación

Gemini base y ajustado fallaron las mismas categorías: RES-07, RES-08, RES-15 y RES-16. En estos casos respondieron «consulta», mientras que las etiquetas congeladas distinguen el área temática («acceso» o «facturacion») incluso cuando el usuario pide información. Claude compartió esos cuatro errores y clasificó RES-14 como «tecnico» en lugar de «facturacion», ante una exposición de facturas de terceros. Se mantiene la anotación original para no cambiar el criterio después de ver el test.

El empate de Gemini no demuestra ausencia de aprendizaje: las respuestas del ajustado fueron más cortas, pero esa adaptación no mejoró las etiquetas medidas. No se realizaron más ajustes para intentar mejorar este test.

La calidad y veracidad del campo «respuesta» no se puntúan semánticamente. Por ejemplo, Gemini base afirmó en RES-15 que los precios incluían impuestos y en RES-16 que no había descuentos automáticos, sin disponer en el prompt de una política comercial que lo respaldara. JSON válido y clasificación correcta no garantizan una respuesta de soporte adecuada. Algunas respuestas objetivo también son genéricas; convendría revisar datos y política de clasificación para un estudio futuro, con otro test reservado.

El test tiene solo 30 casos: cada caso representa 3,33 puntos porcentuales. No se han calculado costes reales de operación ni intervalos de incertidumbre de las latencias. La elección favorece Gemini base para servicio alojado sencillo, Qwen ajustado para control local y Claude cuando prima la latencia observada; el coste definitivo sigue pendiente de facturación.

## Reproducibilidad y contenido de la entrega

`evaluar.py` realiza por defecto una revisión local; solo consulta APIs con `--ejecutar`. Guarda un marcador antes de cada solicitud, omite intentos ya registrados y se limita a 30 por condición. Las consultas de prueba fueron el primer caso de cada condición: están incluidas en los 30, no son extras. Las 90 consultas nuevas se conservaron y no se reenvían al reanudar en esta misma carpeta. El registro no protege frente a borrar resultados o ejecutar copias independientes.

`preparar_entrega.py` audita y vuelve a generar este informe y la tabla exclusivamente desde archivos. Verifica los 30 casos únicos por condición, los protocolos, los cuerpos de respuesta y las valoraciones. No utiliza red ni necesita nuevas llamadas de pago. Puede ejecutarse con `.venv/bin/python preparar_entrega.py` después de instalar `requirements.txt`.

La entrega incluye conversor, evaluador, pruebas locales, configuración de ejemplo, datos convertidos y originales, referencia congelada de S7, respuestas, evidencias, informe, tablas CSV/JSON y errores de clasificación por caso. `resultados/auditoria_final.json` recoge la comprobación; `MANIFIESTO_SHA256.json` permite verificar el contenido del ZIP. Se excluyen `.env`, credenciales, entornos Python y cachés. No se realizó la ampliación opcional con salidas estructuradas.
