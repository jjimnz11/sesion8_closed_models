"""Audita respuestas existentes y genera la entrega. No realiza llamadas de red."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import zipfile

from dotenv import dotenv_values
import evaluar as ev

ROOT = Path(__file__).resolve().parent
LABELS = {'qwen_base': 'Qwen base', 'qwen_fewshot': 'Qwen few-shot',
          'qwen_lora': 'Qwen ajustado', 'gemini_base': 'Gemini base',
          'gemini_ajustado': 'Gemini ajustado', 'claude': 'Claude Haiku 4.5 + few-shot'}
METRICS = ('json_valido', 'esquema_valido', 'categoria_correcta', 'prioridad_correcta', 'ambas_correctas')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def total(rows, key):
    values = [r.get(key) for r in rows]
    return sum(values) if all(isinstance(v, int) for v in values) else None


def main():
    cases, frozen = ev.check()
    expected = {r['id']: r for r in cases}
    env = dotenv_values(ROOT / '.env.example')  # Solo configuración pública.
    cfg = {'project': env['GOOGLE_CLOUD_PROJECT'], 'location': env['GOOGLE_CLOUD_LOCATION'],
           'base': env['GEMINI_BASE_MODEL'], 'endpoint': env['GEMINI_TUNED_ENDPOINT'],
           'claude': env['ANTHROPIC_MODEL']}
    metrics, errors, audit = [], [], {}
    for condition, label in LABELS.items():
        if condition.startswith('qwen'):
            results = ev.read_jsonl(ROOT / f'referencia_s7/resultados/test/{condition}.jsonl')
            provider = 'Local: Mac, PyTorch MPS'
            api_models = sorted({r['model'] for r in results})
        else:
            folder = ROOT / 'resultados' / condition
            assert len(list(folder.glob('*.intento.json'))) == 30
            assert len(list(folder.glob('*.respuesta.json'))) == 30
            assert len(list(folder.glob('*.api.json'))) == 30
            protocol = json.loads((folder / 'protocolo.json').read_text())
            specs = [ev.request_spec(condition, r, cfg) for r in cases]
            content = {'condicion': condition, 'datos': frozen, 'solicitudes': specs}
            signature = hashlib.sha256(ev.encoded(content)).hexdigest()
            assert protocol['sha256'] == signature
            assert hashlib.sha256(ev.encoded({k:v for k,v in protocol.items() if k != 'sha256'})).hexdigest() == signature
            results, api_models = [], set()
            for i, case in enumerate(cases, 1):
                marker = json.loads((folder / f'{i:02d}.intento.json').read_text())
                result = json.loads((folder / f'{i:02d}.respuesta.json').read_text())
                api = json.loads((folder / f'{i:02d}.api.json').read_text())
                assert marker['id'] == result['id'] == case['id']
                assert marker['sha256'] == signature
                raw, stop, usage, inp, out = ev.extract(condition, api)
                assert (raw, stop, usage, inp, out) == (
                    result['respuesta_original'], result['parada'], result['usage_original'],
                    result['tokens_entrada'], result['tokens_salida'])
                assert not result.get('error')
                assert stop == ('end_turn' if condition == 'claude' else 'STOP')
                api_models.add(api.get('modelVersion', api.get('model')))
                results.append(result)
            api_models = sorted(api_models)
            provider = 'Anthropic API directa' if condition == 'claude' else 'Google Cloud, multirregión us'
        assert len(results) == 30 and {r['id'] for r in results} == set(expected)
        item = {'condicion': condition, 'modelo': label, 'proveedor_hardware': provider, 'casos': 30}
        for result in results:
            case = expected[result['id']]
            verdict = ev.validate_answer(result['respuesta_original'], case['objetivo'])
            assert verdict == result['valoracion']
            if not verdict['ambas_correctas']:
                parsed = json.loads(result['respuesta_original']) if verdict['json_valido'] else {}
                errors.append({'condicion': condition, 'id': case['id'], 'incidencia': case['incidencia'],
                               'categoria_objetivo': case['objetivo']['categoria'],
                               'categoria_predicha': parsed.get('categoria'),
                               'prioridad_objetivo': case['objetivo']['prioridad'],
                               'prioridad_predicha': parsed.get('prioridad')})
        for metric in METRICS:
            count = sum(r['valoracion'][metric] for r in results)
            item[metric + '_n'] = count
            item[metric + '_pct'] = round(count * 100 / 30, 2)
        item.update(latencia_mediana_s=statistics.median(r['latencia_s'] for r in results),
                    tokens_entrada=total(results, 'tokens_entrada'),
                    tokens_salida=total(results, 'tokens_salida'), coste_inferencia_usd=None)
        metrics.append(item)
        audit[condition] = {'casos_unicos': 30, 'valoraciones_recalculadas': True,
                            'modelos_registrados': api_models, 'errores_ejecucion': sum(bool(r.get('error')) for r in results)}

    output = ROOT / 'resultados'
    write_json(output / 'comparacion_final.json', metrics)
    write_csv(output / 'comparacion_final.csv', metrics)
    write_csv(output / 'errores_clasificacion.csv', errors)
    write_json(output / 'auditoria_final.json', {'red_utilizada': False, 'protocolo': frozen,
               'condiciones': audit, 'nuevos_intentos_api': 90, 'resultados_qwen_reutilizados': 90})
    table = '| Condición | JSON válido | Categoría | Prioridad | Ambas | Mediana (s) |\n|---|---:|---:|---:|---:|---:|\n'
    for r in metrics:
        cells = [f"{r[m+'_n']}/30 ({r[m+'_pct']:.2f} %)" for m in ['json_valido','categoria_correcta','prioridad_correcta','ambas_correctas']]
        table += '| ' + ' | '.join([r['modelo'], *cells, f"{r['latencia_mediana_s']:.3f}"]) + ' |\n'
    tokens = '| Condición | Tokens entrada | Tokens salida | Proveedor / hardware |\n|---|---:|---:|---|\n'
    for r in metrics:
        tokens += f"| {r['modelo']} | {r['tokens_entrada']} | {r['tokens_salida']} | {r['proveedor_hardware']} |\n"
    report = f'''# Sesión 8 - Comparación de modelos abiertos y cerrados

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

{table}

El esquema también fue válido en 30/30 casos en cada condición. No se registraron errores de ejecución en las 90 consultas nuevas. Todas las respuestas de Gemini terminaron con STOP y las de Claude con end_turn; no se observó truncamiento por límite de salida.

## Fine-tuning real y evidencia

El trabajo se realizó en un proyecto personal de Google Cloud, en lugar de un proyecto facilitado por el laboratorio. Esta diferencia de entorno se declara expresamente. La consola mostró ajuste supervisado finalizado sin errores el 13/12/2026 a las 01:08:30, hora de Madrid, tras crearse a las 00:43:36.

- Proyecto: `ai-engineering-sesion-8-517520` (número `40116224815`).
- Modelo base: `gemini-3.1-flash-lite`.
- Trabajo: `projects/40116224815/locations/us-central1/tuningJobs/4453152049613242368`.
- Modelo resultante: `projects/40116224815/locations/us/models/2406399944643575808@1`.
- Endpoint utilizado: `{cfg['endpoint']}`.
- Entrenamiento: `us-central1`; inferencia ajustada: `us`.
- Tres épocas, multiplicador de tasa de aprendizaje 2 y adaptador 4, según detalles de consola.
- Versión 1, punto de control 4, identificado como predeterminado del trabajo.
- 240 ejemplos de entrenamiento, 60.286 tokens del conjunto y 30 ejemplos de validación.
- Datos: `gs://s8-gemini-datos-jesus-20261212/train_gemini.jsonl` y `validacion_gemini.jsonl` en el mismo bucket.

`evidencias/entrenamiento.json` y la captura de finalización documentan el entrenamiento. Los 30 cuerpos de API de `resultados/gemini_ajustado/` y su protocolo documentan predicciones reales contra el endpoint ajustado. El nombre genérico devuelto por la API no sustituye al identificador de endpoint guardado en cada solicitud del protocolo.

Qwen: `Qwen/Qwen3-0.6B`, revisión `c1899de289a04d12100db370d81485cdf75e47ca`. Claude: `claude-haiku-4-5-20251001`, confirmado también en las respuestas del proveedor. Los identificadores de Google y Claude se guardan en variables de entorno; la entrega incluye `.env.example` sin secretos.

## Tokens, latencia y coste

{tokens}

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
'''
    (ROOT / 'INFORME.md').write_text(report)
    # Lista permitida: jamás empaquetar el .env real, credenciales ni entornos.
    files = [ROOT / name for name in ['INFORME.md','README.md','evaluar.py','preparar_entrega.py',
             'convertir_datos.py','test_limites.py','requirements.txt','.env.example','.gitignore',
             'conversion_verificada.json','relacion_ids.jsonl']]
    for folder in ['datos_originales','para_subir','evaluacion_reservada','referencia_s7','evidencias','resultados']:
        files += [p for p in (ROOT / folder).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix in ('.json','.jsonl','.csv','.py','.txt','.png')]
    files = sorted(set(files))
    assert all(p.exists() for p in files)
    for p in files:
        if p.suffix in ('.json','.jsonl','.csv','.py','.txt','.md') or p.name == '.env.example':
            data = p.read_bytes()
            assert not re.search(rb'sk-ant-[A-Za-z0-9_-]{20,}', data), p.name
            assert (b'-----BEGIN ' + b'PRIVATE KEY-----') not in data, p.name
            assert not re.search(rb'AIza[A-Za-z0-9_-]{35}', data), p.name
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    write_json(ROOT / 'MANIFIESTO_SHA256.json', manifest)
    files.append(ROOT / 'MANIFIESTO_SHA256.json')
    archive = ROOT / 'entrega-sesion-8.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, 'sesion-8-modelos-cerrados/' + str(p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert not any(Path(n).name == '.env' for n in z.namelist())
        for name, digest in manifest.items():
            assert hashlib.sha256(z.read('sesion-8-modelos-cerrados/' + name)).hexdigest() == digest
    print(f'Entrega auditada: 6 condiciones x 30 casos; {len(files)} archivos; {archive.name}. Cero llamadas de red.')


if __name__ == '__main__':
    main()
