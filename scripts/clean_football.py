#!/usr/bin/env python3
"""F01-T02: deterministic cleaning of acquired Wikipedia snapshots (stdlib only)."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
RAW_FILES = ('articles.jsonl', 'corpus_preview.txt', 'candidates.json', 'ATTRIBUTION.txt')
OTHER = re.compile(r'\b(?:f[uú]tbol (?:americano|australiano|canadiense|ga[eé]lico|sala|playa|indoor|de reglas internacionales|de sal[oó]n|de playa)|futsal|rugby|balompi[eé] de playa|arena football|american football|nfl|super bowl)\b', re.I)
POSITIVE = re.compile(r'\b(?:f[uú]tbol|futbolistas?|balompi[eé]|futbol[ií]stic[oa]s?|uefa|fifa|conmebol)\b', re.I)
# Preserve ZWJ/ZWNJ, variation selectors, punctuation and accents; remove common invisible artifacts.
INVISIBLE = dict.fromkeys(map(ord, '\u00ad\u200b\u200e\u200f\u2060\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069'), None)
CITATION = re.compile(r'\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]|\[\s*cita requerida\s*\]', re.I)
WORD = re.compile(r'[^\W_]+', re.UNICODE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(text):
    return digest(text.encode('utf-8'))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def encoded_json(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def jsonl(records):
    return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records).encode('utf-8')


def atomic_write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def normalize(text):
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n').translate(INVISIBLE))
    result = []
    for line in text.split('\n'):
        line = CITATION.sub('', line)
        line = re.sub(r'[^\S\n]+', ' ', line).strip()
        line = re.sub(r' +([,.;:!?])', r'\1', line)
        line = re.sub(r'([¿¡]) +', r'\1', line)
        if line:
            result.append(line)
    return '\n\n'.join(result)


def classify(record, policy):
    title = unicodedata.normalize('NFC', record['title'])
    override = policy['title_overrides'].get(title)
    if override:
        return override['decision'], 'manual_policy: ' + override['reason']
    if OTHER.search(title):
        return 'exclude', 'other_sport_in_title'
    # Use lead and categories, not whole articles: football history may mention other codes.
    lead = record['text'].split('\n\n', 1)[0][:700]
    categories = ' '.join(record['categories'])
    if OTHER.search(lead) and not POSITIVE.search(OTHER.sub('', lead)):
        return 'review', 'other_sport_in_lead'
    if OTHER.search(categories) and not POSITIVE.search(OTHER.sub('', categories + ' ' + lead + ' ' + title)):
        return 'review', 'other_sport_in_categories'
    if POSITIVE.search(OTHER.sub('', title + ' ' + lead + ' ' + categories)):
        return 'keep', 'association_football_signal'
    return 'review', 'insufficient_football_signal'


def prepare(record, policy):
    text = normalize(record['text'])
    clean_bytes = len(text.encode('utf-8'))
    decision, reason = classify(record, policy)
    if decision == 'keep' and clean_bytes < policy['min_article_bytes']:
        decision, reason = 'exclude', 'too_short_after_cleaning'
    audit = dict(page_id=record['page_id'], revision_id=record['revision_id'], title=record['title'],
                 theme=record['theme'], decision=decision, reason=reason, raw_bytes=record['text_bytes'],
                 clean_bytes=clean_bytes, raw_sha256=record['sha256'], clean_sha256=text_hash(text))
    if decision != 'keep':
        audit.update(preview=text[:400], categories=record['categories'])
    out = {k:v for k,v in record.items() if k not in ('text','sha256','text_bytes','html')}
    out.update(text=text, text_bytes=clean_bytes, sha256=text_hash(text), raw_sha256=record['sha256'],
               raw_text_bytes=record['text_bytes'], cleaning='NFC; invisible formatting artifacts; numeric citations; whitespace and punctuation spacing; paragraph separation')
    return out, audit


def shingles(text, size):
    words = WORD.findall(text.casefold())
    return {tuple(words[i:i+size]) for i in range(len(words)-size+1)}


def deduplicate(prepared, policy):
    accepted, audit, seen, index = [], [], {}, []
    threshold = policy['jaccard_threshold']
    for record, entry in prepared:
        audit.append(entry)
        if entry['decision'] != 'keep':
            continue
        h = record['sha256']
        if h in seen:
            entry.update(decision='exclude', reason='exact_duplicate', duplicate_of=seen[h], similarity=1.0)
            continue
        current = shingles(record['text'], policy['shingle_words'])
        duplicate = None
        if current:
            for prev_id, previous in index:
                if not previous or min(len(current), len(previous))/max(len(current), len(previous)) < threshold:
                    continue
                intersection = len(current & previous)
                similarity = intersection / (len(current)+len(previous)-intersection)
                if similarity >= threshold:
                    duplicate = (prev_id, similarity)
                    break
        if duplicate:
            entry.update(decision='exclude', reason='near_duplicate', duplicate_of=duplicate[0], similarity=duplicate[1])
            continue
        seen[h] = record['page_id']
        index.append((record['page_id'], current))
        accepted.append(record)
    return accepted, audit


def validate_policy(policy):
    if policy['schema_version'] != 1 or policy['min_article_bytes'] < 1 or policy['shingle_words'] < 1 or not 0 < policy['jaccard_threshold'] <= 1:
        raise ValueError('Invalid cleaning policy')
    for title, override in policy['title_overrides'].items():
        if not title or override['decision'] not in ('keep','exclude','review') or not override['reason'].strip():
            raise ValueError('Invalid override: ' + title)


def read_raw(root):
    manifest = load(root/'manifest.json')
    for name in RAW_FILES:
        if digest((root/name).read_bytes()) != manifest['files'][name]:
            raise ValueError('Raw file hash mismatch: ' + name)
    records = [json.loads(line) for line in (root/'articles.jsonl').read_text(encoding='utf-8').split('\n') if line.strip()]
    revisions = []
    for r in records:
        if (r['language'] != 'es' or type(r['page_id']) is not int or type(r['revision_id']) is not int
                or min(r['page_id'],r['revision_id']) <= 0 or r['sha256'] != text_hash(r['text'])
                or r['text_bytes'] != len(r['text'].encode('utf-8')) or not r['title'] or not r['theme']):
            raise ValueError('Invalid raw document: ' + str(r.get('page_id')))
        for key in ('categories','revision_url','history_url','license','license_url','attribution','url'):
            if key not in r:
                raise ValueError('Missing raw metadata: '+key)
        revisions.append({k:r[k] for k in ('page_id','revision_id','sha256')})
    if (len({r['page_id'] for r in records}) != len(records) or revisions != manifest['revisions']
            or len(records) != manifest['accepted_documents'] or sum(r['text_bytes'] for r in records) != manifest['text_bytes']):
        raise ValueError('Raw manifest count, revision or size mismatch')
    return records, manifest


def process(records, policy, workers):
    start = time.perf_counter()
    fn = partial(prepare, policy=policy)
    if workers == 1:
        prepared = list(map(fn, records))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            prepared = list(pool.map(fn, records, chunksize=4))
    prep_seconds = time.perf_counter()-start
    start = time.perf_counter()
    accepted, audit = deduplicate(prepared, policy)
    return accepted, audit, {'prepare_seconds':prep_seconds,'deduplicate_seconds':time.perf_counter()-start}


def run(args):
    raw, out = args.raw.resolve(), args.out.resolve()
    if raw == out or raw in out.parents or out in raw.parents:
        raise ValueError('Raw and output directories must be disjoint')
    policy = load(args.config)
    validate_policy(policy)
    records, manifest = read_raw(raw)
    accepted, audit, timings = process(records, policy, args.workers)
    outputs = {'articles.jsonl':jsonl(accepted), 'decisions.jsonl':jsonl(audit),
               'review.jsonl':jsonl([a for a in audit if a['decision']=='review']),
               'corpus_clean.txt': ('\n\n'.join(r['text'] for r in accepted)+ ('\n' if accepted else '')).encode('utf-8')}
    attribution = ['Wikipedia en español — colaboradores de cada artículo.', 'Licencia general CC BY-SA 4.0; revisar excepciones.', 'Cambios: extracción de párrafos, normalización Unicode y limpieza de espacios y citas; filtrado y deduplicación de documentos.']
    attribution.extend(f"{r['title']} | {r['revision_url']} | {r['history_url']} | {r['license_url']}" for r in accepted)
    outputs['ATTRIBUTION.txt'] = ('\n'.join(attribution)+'\n').encode('utf-8')
    clean_bytes = sum(r['text_bytes'] for r in accepted)
    summary = {'schema_version':1,'stage':'cleaning; NOT split or validated for training',
               'raw_manifest_sha256':digest((raw/'manifest.json').read_bytes()), 'raw_articles_sha256':manifest['files']['articles.jsonl'],
               'policy_sha256':digest(encoded_json(policy)), 'policy':policy,
               'raw_documents':len(records),'raw_text_bytes':manifest['text_bytes'], 'accepted_documents':len(accepted),
               'clean_text_bytes':clean_bytes,'target_bytes':args.target_bytes,'target_reached':clean_bytes>=args.target_bytes,
               'decision_counts':dict(Counter(a['decision'] for a in audit)), 'reason_counts':dict(Counter(a['reason'] for a in audit)),
               'theme_counts':dict(Counter(r['theme'] for r in accepted)),
               'theme_bytes':{theme:sum(r['text_bytes'] for r in accepted if r['theme']==theme) for theme in sorted({r['theme'] for r in accepted})},
               'files':{name:digest(data) for name,data in outputs.items()}, 'workers':args.workers,'timings':timings}
    out.mkdir(parents=True,exist_ok=True)
    for name,data in outputs.items():
        atomic_write(out/name,data)
    atomic_write(out/'manifest.json',encoded_json(summary))
    print(json.dumps(summary,ensure_ascii=True,indent=2))
    return 0 if summary['target_reached'] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw/football')
    p.add_argument('--out',type=Path,default=ROOT/'data/processed/football_clean')
    p.add_argument('--config',type=Path,default=ROOT/'configs/football_cleaning.json')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--target-bytes',type=int,default=2_000_000)
    args=p.parse_args()
    if args.workers<1 or args.target_bytes<1: p.error('Positive workers and target required')
    try:
        return run(args)
    except Exception as err:
        print(f'Cleaning failed: {err}',file=sys.stderr)
        return 1

if __name__ == '__main__':
    sys.exit(main())
