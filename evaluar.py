"""Evaluación S8. Por defecto solo revisa archivos; --ejecutar realiza llamadas de pago.
Máximo 30 intentos por condición. Un intento reservado nunca se reenvía,
incluso tras un corte de conexión. No contiene operaciones de entrenamiento.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'referencia_s7'))
from curso.common import assert_frozen, basic_prompt, messages, read_jsonl, validate_answer, validate_splits
from curso.http import bounded_json
from dotenv import load_dotenv
load_dotenv(ROOT/'.env', override=False)
CONDITIONS = ('gemini_base', 'gemini_ajustado', 'claude')
OUT = ROOT/'resultados'
LIMIT = 30
OUTPUT_TOKENS = 180


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True).encode('utf-8')


def save(path, obj):
    # Reemplazo atómico: un corte no deja un JSON parcialmente escrito.
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        f.write(encoded(obj)); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def settings():
    return {'project': os.getenv('GOOGLE_CLOUD_PROJECT', ''),
            'location': os.getenv('GOOGLE_CLOUD_LOCATION', 'us'),
            'base': os.getenv('GEMINI_BASE_MODEL', 'gemini-3.1-flash-lite'),
            'endpoint': os.getenv('GEMINI_TUNED_ENDPOINT', ''),
            'claude': os.getenv('ANTHROPIC_MODEL', 'claude-haiku-4-5-20251001')}


def check():
    frozen = assert_frozen()
    counts = validate_splits()
    assert counts == {'train': 240, 'validacion': 30, 'test': 30}, counts
    rows = read_jsonl(ROOT/'referencia_s7/datos/test.jsonl')
    # Los originales Qwen deben pertenecer exactamente al mismo protocolo y test.
    expected = {r['id']: r for r in rows}
    for cond in ('qwen_base', 'qwen_fewshot', 'qwen_lora'):
        results = read_jsonl(ROOT/f'referencia_s7/resultados/test/{cond}.jsonl')
        assert len(results) == LIMIT and {r['id'] for r in results} == set(expected)
        for r in results:
            assert r['experimento'] == frozen
            assert r['objetivo'] == expected[r['id']]['objetivo']
            assert r['incidencia'] == expected[r['id']]['incidencia']
            assert r['valoracion'] == validate_answer(r['respuesta_original'], r['objetivo'])
    return rows, frozen


def request_spec(condition, row, cfg):
    if condition == 'claude':
        body = {'model': cfg['claude'], 'system': basic_prompt(),
                'messages': messages(row['incidencia'], fewshot=True)[1:],
                'max_tokens': OUTPUT_TOKENS, 'temperature': 0}
        url = 'https://api.anthropic.com/v1/messages'
    else:
        if cfg['location'] not in ('us', 'eu'):
            raise ValueError('Usar la multirregión us o eu para Gemini 3 ajustado')
        if not re.fullmatch(r'[a-z][a-z0-9-]{4,61}', cfg['project']):
            raise ValueError('Falta GOOGLE_CLOUD_PROJECT válido')
        if cfg['base'] != 'gemini-3.1-flash-lite':
            raise ValueError('El protocolo fija gemini-3.1-flash-lite')
        model = f"projects/{cfg['project']}/locations/{cfg['location']}/publishers/google/models/{cfg['base']}"
        if condition == 'gemini_ajustado':
            model = cfg['endpoint']
            pattern = rf"projects/({re.escape(cfg['project'])}|40116224815)/locations/{cfg['location']}/endpoints/[A-Za-z0-9_-]+"
            if not re.fullmatch(pattern, model):
                raise ValueError('Falta GEMINI_TUNED_ENDPOINT del proyecto y multirregión correctos')
        url = f"https://aiplatform.{cfg['location']}.rep.googleapis.com/v1/{model}:generateContent"
        body = {'systemInstruction': {'parts': [{'text': basic_prompt()}]},
                'contents': [{'role': 'user', 'parts': [{'text': row['incidencia']}]}],
                'generationConfig': {'temperature': 0, 'maxOutputTokens': OUTPUT_TOKENS,
                                     'candidateCount': 1, 'thinkingConfig': {'thinkingLevel': 'MINIMAL'}}}
    if len(encoded(body)) > 24000:
        raise ValueError('Entrada excesiva: no se envía')
    return url, body


def credentials(condition, cfg):
    # No se obtienen credenciales ni se usa red en el modo de comprobación.
    if condition == 'claude':
        key = os.getenv('ANTHROPIC_API_KEY')
        if not key:
            raise ValueError('Configura ANTHROPIC_API_KEY en .env; no la compartas por chat')
        return {'x-api-key': key, 'anthropic-version': '2023-06-01'}
    token = os.getenv('GOOGLE_ACCESS_TOKEN')
    if not token:
        import google.auth
        from google.auth.transport.requests import Request
        creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
        creds.refresh(Request())
        token = creds.token
    return {'Authorization': f'Bearer {token}', 'x-goog-user-project': cfg['project']}


def http_call(url, body, headers):
    import requests
    # requests no reintenta por defecto; se fija explícitamente a cero. Sin redirecciones.
    with requests.Session() as session:
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
        response = session.post(url, json=body, headers=headers,
                                timeout=(10, 90), stream=True, allow_redirects=False)
        if response.status_code != 200:
            code = response.status_code
            response.close()
            raise RuntimeError(f'HTTP {code}; ejecución detenida, sin reintento')
        return bounded_json(response, max_seconds=90)


def extract(condition, data):
    if condition == 'claude':
        text = ''.join(p.get('text','') for p in data.get('content',[]) if p.get('type') == 'text')
        usage = data.get('usage', {})
        return text, data.get('stop_reason'), usage, usage.get('input_tokens'), usage.get('output_tokens')
    candidates = data.get('candidates', [])
    candidate = candidates[0] if candidates else {}
    text = ''.join(p.get('text','') for p in candidate.get('content',{}).get('parts',[]) if not p.get('thought'))
    usage = data.get('usageMetadata', {})
    return text, candidate.get('finishReason'), usage, usage.get('promptTokenCount'), usage.get('candidatesTokenCount')


def run(condition, rows, cfg, frozen, headers, directory=OUT, transport=http_call, stop_after=30):
    if len(rows) != LIMIT or len({r['id'] for r in rows}) != LIMIT:
        raise ValueError('Se exigen exactamente 30 casos únicos')
    if not 1 <= stop_after <= LIMIT:
        raise ValueError('Máximo de 1 a 30 intentos por ejecución')
    # Preparar todo antes del primer envío. No cambia protocolo tras observar test.
    specs = [request_spec(condition, row, cfg) for row in rows]
    protocol = {'condicion': condition, 'datos': frozen, 'solicitudes': specs}
    signature = hashlib.sha256(encoded(protocol)).hexdigest()
    folder = directory/condition
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'ejecucion.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Ya hay una ejecución de esta condición') from None
        protocol_path = folder/'protocolo.json'
        if protocol_path.exists():
            if json.loads(protocol_path.read_text())['sha256'] != signature:
                raise ValueError('El protocolo cambió: no se permite repetir el test')
        else:
            save(protocol_path, {'sha256': signature, **protocol})
        count = 0
        for i, (row, (url, body)) in enumerate(zip(rows, specs), 1):
            marker = folder/f'{i:02d}.intento.json'
            result_path = folder/f'{i:02d}.respuesta.json'
            # Marca ANTES de la red: incluso un timeout no provoca un segundo envío.
            if marker.exists():
                continue
            with marker.open('x') as f:
                json.dump({'id': row['id'], 'fecha_unix': time.time(), 'sha256': signature}, f)
                f.flush(); os.fsync(f.fileno())
            started = time.monotonic()
            try:
                data = transport(url, body, headers)
                # Guardar cuerpo original antes de interpretar el texto.
                save(folder/f'{i:02d}.api.json', data)
                raw, reason, usage, tokens_in, tokens_out = extract(condition, data)
                result = {'id': row['id'], 'condicion': condition, 'respuesta_original': raw,
                          'latencia_s': time.monotonic()-started, 'parada': reason,
                          'usage_original': usage, 'tokens_entrada': tokens_in, 'tokens_salida': tokens_out,
                          'coste_usd': None, 'coste_metodo': 'No devuelto por la API; consultar facturación',
                          'valoracion': validate_answer(raw, row['objetivo']), 'error': None}
                save(result_path, result)
            except Exception as exc:
                # No guardar secretos ni cuerpos de error que puedan contener credenciales.
                save(result_path, {'id': row['id'], 'error': type(exc).__name__,
                                  'respuesta_original': None, 'latencia_s': time.monotonic()-started,
                                  'valoracion': validate_answer(None, row['objetivo'])})
                raise RuntimeError(f'Intento {i} detenido ({type(exc).__name__}); no se reintentará') from None
            count += 1
            print(f'{condition}: caso {i}/30 guardado', flush=True)
            if count >= stop_after:
                break
        return count


def summary(rows):
    output = []
    for condition in ('qwen_base','qwen_fewshot','qwen_lora',*CONDITIONS):
        if condition.startswith('qwen'):
            results = read_jsonl(ROOT/f'referencia_s7/resultados/test/{condition}.jsonl')
            attempted = len(results)
        else:
            results = []
            attempted = len(list((OUT/condition).glob('*.intento.json')))
            for i, row in enumerate(rows,1):
                p = OUT/condition/f'{i:02d}.respuesta.json'
                if p.exists():
                    results.append(json.loads(p.read_text()))
                elif (OUT/condition/f'{i:02d}.intento.json').exists():
                    results.append({'id':row['id'],'valoracion':validate_answer(None,row['objetivo']), 'error':'Interrumpido'})
        complete = attempted == LIMIT
        item = {'condicion':condition, 'estado':'completa' if complete else 'pendiente', 'intentos':attempted}
        for metric in ('json_valido','categoria_correcta','prioridad_correcta','esquema_valido'):
            item[metric+'_porcentaje'] = round(100*sum(r['valoracion'][metric] for r in results)/LIMIT,2) if complete else None
        latencies = [r['latencia_s'] for r in results if r.get('latencia_s') is not None]
        item['latencia_mediana_s'] = statistics.median(latencies) if latencies else None
        item['coste_usd'] = None
        output.append(item)
    OUT.mkdir(exist_ok=True)
    save(OUT/'comparacion.json',output)
    with (OUT/'comparacion.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=output[0].keys());writer.writeheader();writer.writerows(output)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condicion',choices=CONDITIONS)
    parser.add_argument('--ejecutar',action='store_true',help='Autoriza llamadas de pago a UNA condición')
    parser.add_argument('--max-nuevas',type=int,default=30,choices=range(1,31))
    args=parser.parse_args()
    rows,frozen=check();cfg=settings()
    print('Datos verificados: 240 entrenamiento / 30 validación / 30 test. Qwen verificado.')
    if args.ejecutar:
        if not args.condicion: parser.error('Elige --condicion; no se ejecutan las tres a la vez')
        for row in rows: request_spec(args.condicion,row,cfg)
        headers=credentials(args.condicion,cfg)
        run(args.condicion,rows,cfg,frozen,headers,stop_after=args.max_nuevas)
    else:
        print('MODO LOCAL: cero llamadas API. Evaluación de pago NO ejecutada.')
    for item in summary(rows):
        print(item['condicion'],item['estado'],f"{item['intentos']}/30")

if __name__ == '__main__':
    main()
