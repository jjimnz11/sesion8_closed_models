"""Convierte la entrega congelada S7 a Gemini sin modificar ejemplos ni particiones."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origen', type=Path, required=True)
    args = parser.parse_args()
    source = args.origen.resolve()
    dest = Path(__file__).resolve().parent
    manifest = json.loads((source/'config/experimento-congelado.json').read_text())
    for name, expected in manifest['files'].items():
        if sha(source/name) != expected:
            raise ValueError(f'La fuente difiere del protocolo congelado: {name}')
    prompt = (source/'prompts/basico.txt').read_text(encoding='utf-8').strip()
    splits = {s: read(source/f'datos/{s}.jsonl') for s in ('train','validacion','test')}
    ids, texts, families = set(), set(), set()
    for split, rows in splits.items():
        local_families = set()
        for row in rows:
            text = ' '.join(row['incidencia'].casefold().split())
            assert row['id'] not in ids and text not in texts
            assert row['familia'] not in families
            ids.add(row['id']); texts.add(text); local_families.add(row['familia'])
        families.update(local_families)
    assert len(splits['validacion']) == len(splits['test']) == 30
    fewshot_ids = json.loads((source/'prompts/fewshot-ids.json').read_text())
    assert set(fewshot_ids) <= {r['id'] for r in splits['train']}
    mappings, stats = [], {}
    for split, rows in splits.items():
        # La copia original conserva IDs, familias y etiquetas para evaluación posterior.
        write(dest/f'datos_originales/{split}.jsonl', rows)
        converted = []
        for line, row in enumerate(rows, 1):
            obj = {'systemInstruction': {'parts': [{'text': prompt}]},
                   'contents': [
                       {'role': 'user', 'parts': [{'text': row['incidencia']}]},
                       {'role': 'model', 'parts': [{'text': json.dumps(row['objetivo'], ensure_ascii=False)}]}]}
            converted.append(obj)
            mappings.append({'particion': split, 'linea': line, 'id_original': row['id']})
        # Test queda separado de los archivos destinados al formulario de entrenamiento.
        folder = 'evaluacion_reservada' if split == 'test' else 'para_subir'
        target = dest/f'{folder}/{split}_gemini.jsonl'
        write(target, converted)
        reread = read(target)
        assert len(reread) == len(rows)
        for obj, row in zip(reread, rows):
            assert obj['systemInstruction']['parts'][0]['text'] == prompt
            assert obj['contents'][0]['parts'][0]['text'] == row['incidencia']
            assert json.loads(obj['contents'][1]['parts'][0]['text']) == row['objetivo']
        chars = sum(len(prompt)+len(r['incidencia'])+len(json.dumps(r['objetivo'],ensure_ascii=False)) for r in rows)
        stats[split] = {'ejemplos': len(rows), 'caracteres_contenido': chars,
                        'archivo': str(target.relative_to(dest)), 'sha256': sha(target)}
    write(dest/'relacion_ids.jsonl', mappings)
    for name in ('prompts/basico.txt','prompts/fewshot-ids.json','config/experimento-congelado.json'):
        target = dest/'referencia_s7'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source/name).read_bytes())
    report = {'origen': str(source), 'huellas_s7_verificadas': manifest['files'],
              'particiones': stats, 'comprobaciones': ['IDs, textos y familias separados',
              'few-shot solo de train', 'conversión reversible sin cambios en contenidos',
              'test separado: NO subir para entrenamiento ni validación'],
              'formato_documentado': 'https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/supervised-tuning/prepare-data'}
    (dest/'conversion_verificada.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
