#!/usr/bin/env python3
"""F01-T01: acquire and preserve Wikipedia article snapshots. Standard library only."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = 'https://es.wikipedia.org/w/api.php'
LICENSE = 'https://creativecommons.org/licenses/by-sa/4.0/'
ROOT = Path(__file__).resolve().parents[1]
UA = 'DATAFootballCorpus/0.1 (academic research; https://github.com/Leandro0210/DATA; https://github.com/Leandro0210)'


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


class ApiError(RuntimeError):
    def __init__(self, code, detail):
        super().__init__(f'{code}: {detail}')
        self.code = code


class Client:
    def __init__(self, delay=1.5, retries=5, opener=urlopen, sleep=time.sleep):
        self.delay, self.retries, self.opener, self.sleep = delay, retries, opener, sleep
        self.requests = 0

    def get(self, **params):
        url = API + '?' + urlencode(dict(format='json', formatversion=2, maxlag=5, **params))
        for attempt in range(self.retries + 1):
            self.sleep(self.delay)
            self.requests += 1
            retry_after = 0
            try:
                with self.opener(Request(url, headers={'User-Agent': UA, 'Accept':'application/json'}), timeout=60) as response:
                    data = json.load(response)
                    headers = getattr(response, 'headers', {})
                if 'error' not in data:
                    return data
                err = data['error']
                if err['code'] not in {'maxlag', 'ratelimited', 'readonly'}:
                    raise ApiError(err['code'], err.get('info', ''))
                problem = ApiError(err['code'], err.get('info', ''))
                retry_after = float(err.get('lag', 0) or 0)
                try:
                    retry_after = max(retry_after, float(headers.get('Retry-After', '0')))
                except ValueError:
                    retry_after = max(retry_after, 60)
            except HTTPError as err:
                if err.code not in {429, 500, 502, 503, 504}:
                    raise
                problem = err
                try:
                    retry_after = float(err.headers.get('Retry-After', '0'))
                except ValueError:
                    from email.utils import parsedate_to_datetime
                    try:
                        retry_after = max(0, (parsedate_to_datetime(err.headers['Retry-After']) - datetime.now(timezone.utc)).total_seconds())
                    except (ValueError, TypeError, KeyError):
                        retry_after = 60
            except (URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as err:
                problem = err
            if attempt == self.retries:
                raise RuntimeError(f'API retries exhausted: {problem}') from problem
            pause = max(5 * 2**attempt, retry_after)
            print(f'API retry: {problem}; waiting {pause:.1f}s', file=sys.stderr, flush=True)
            self.sleep(pause)


def collect(client, module, params, cap):
    items, continuation = [], {}
    while len(items) < cap:
        result = client.get(action='query', list=module, **params, **continuation)
        items.extend(result['query'][module])
        continuation = result.get('continue', {})
        if not continuation:
            break
    return items[:cap]


def discover(client, config):
    queues = []
    for theme in config['themes']:
        found = []
        if theme['seeds']:
            pages = client.get(action='query', titles='|'.join(theme['seeds']), redirects=1)['query']['pages']
            found.extend((p, 'seed') for p in pages)
        # Search by domain first, then add direct category members (no unbounded recursion).
        search = collect(client, 'search', {'srsearch':theme['query'], 'srnamespace':0, 'srlimit':50}, 100)
        found.extend((p, 'search') for p in search)
        for cat in theme['categories']:
            members = collect(client, 'categorymembers', {'cmtitle':'Categoría:'+cat, 'cmnamespace':0, 'cmtype':'page', 'cmlimit':50}, 50)
            found.extend((p, 'category:'+cat) for p in members)
        queue = deque()
        seen = set()
        for page, origin in found:
            pid = page.get('pageid', 0)
            if pid > 0 and page.get('ns') == 0 and pid not in seen:
                queue.append({'page_id':pid, 'title':page['title'], 'theme':theme['name'], 'discovery':origin})
                seen.add(pid)
        print(f"Discovery {theme['name']}: {len(queue)} candidates", flush=True)
        queues.append(queue)
    result, seen = [], set()
    while any(queues):
        for queue in queues:
            while queue:
                candidate = queue.popleft()
                if candidate['page_id'] not in seen:
                    result.append(candidate)
                    seen.add(candidate['page_id'])
                    break
    return result


class Paragraphs(HTMLParser):
    """Preliminary prose extraction; not the final cleaning pipeline."""
    VOID = set('area base br col embed hr img input link meta param source track wbr'.split())
    SKIP = {'table', 'script', 'style', 'sup', 'figure', 'nav', 'aside', 'ol', 'ul', 'dl', 'math'}
    BAD_CLASSES = {'infobox', 'navbox', 'metadata', 'reference', 'reflist', 'thumb', 'hatnote', 'ambox', 'mw-editsection', 'noprint', 'shortdescription'}
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.parts, self.buffer = [], [], []
        self.in_p = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'br' and self.in_p and not any(skip for _, skip in self.stack):
            self.buffer.append(' ')
        if tag in self.VOID:
            return
        skip = tag in self.SKIP or bool(self.BAD_CLASSES.intersection((attrs.get('class') or '').split()))
        self.stack.append((tag, skip))
        if tag == 'p' and not any(s for _, s in self.stack):
            self.in_p, self.buffer = True, []

    def handle_endtag(self, tag):
        if tag == 'p' and self.in_p:
            text = re.sub(r'\s+', ' ', ''.join(self.buffer)).strip()
            if text:
                self.parts.append(text)
            self.in_p, self.buffer = False, []
        for i in range(len(self.stack)-1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if self.in_p and not any(s for _, s in self.stack):
            self.buffer.append(data)


def make_record(candidate, parsed):
    html = parsed['text']
    if not isinstance(html, str):
        raise ValueError('Expected parse.text string (formatversion=2)')
    parser = Paragraphs()
    parser.feed(html)
    parser.close()
    text = '\n\n'.join(parser.parts)
    rev, pid = int(parsed['revid']), int(parsed['pageid'])
    if rev <= 0 or pid != candidate['page_id']:
        raise ValueError('Unexpected page/revision ID')
    return {**candidate, 'title':parsed['title'], 'revision_id':rev, 'language':'es',
            'url':f'https://es.wikipedia.org/?curid={pid}',
            'revision_url':f'https://es.wikipedia.org/?oldid={rev}',
            'attribution':'Colaboradores de Wikipedia en español; ver historial de la página.',
            'history_url':f'https://es.wikipedia.org/w/index.php?curid={pid}&action=history',
            'license':'CC BY-SA 4.0 (licencia general del texto; revisar excepciones)', 'license_url':LICENSE,
            'categories':[c if isinstance(c, str) else c.get('category', c.get('*', '')) for c in parsed.get('categories', [])],
            'extracted_at_utc':now(), 'text':text, 'sha256':sha(text), 'text_bytes':len(text.encode('utf-8')),
            'html':html, 'html_sha256':sha(html), 'transformation':'Rendered HTML -> paragraph extraction; excludes tables, lists, citations and navigation.'}


def export(root, candidates, target, min_bytes, requests):
    records = []
    for c in candidates:
        path = root / 'pages' / f"{c['page_id']}.json"
        if path.exists():
            record = load(path)
            if (record['page_id'] != c['page_id'] or sha(record['text']) != record['sha256'] or
                    sha(record['html']) != record['html_sha256'] or len(record['text'].encode('utf-8')) != record['text_bytes']):
                raise ValueError(f'Corrupt snapshot: {path}')
            records.append(record)
    unique, seen = [], set()
    for r in records:
        if r['text_bytes'] >= min_bytes and r['sha256'] not in seen:
            seen.add(r['sha256'])
            unique.append(r)
    for name, lines in [('articles.jsonl', (json.dumps({k:v for k,v in r.items() if k != 'html'}, ensure_ascii=False)+'\n' for r in unique)), ('corpus_preview.txt', (r['text']+'\n\n' for r in unique))]:
        path = root / name
        tmp = path.with_suffix(path.suffix+'.tmp')
        with tmp.open('wb') as f:
            for line in lines:
                f.write(line.encode('utf-8'))
        tmp.replace(path)
    total = sum(r['text_bytes'] for r in unique)
    attribution = ['Wikipedia en español — colaboradores de cada artículo.', 'Licencia general CC BY-SA 4.0: '+LICENSE, 'Excepciones y atribuciones adicionales: https://foundation.wikimedia.org/wiki/Terms_of_Use/es', 'Transformaciones: extracción preliminar de párrafos desde HTML renderizado; se omiten tablas, listas, citas y navegación.', '']
    attribution += [f"{r['title']} | revisión: {r['revision_url']} | historial: {r['history_url']}" for r in unique]
    (root/'ATTRIBUTION.txt').write_bytes(('\n'.join(attribution)+'\n').encode('utf-8'))
    manifest = {'schema_version':1, 'created_at_utc':now(), 'source_api':API, 'candidate_count':len(candidates), 'snapshots':len(records),
                'accepted_documents':len(unique), 'excluded_short':sum(r['text_bytes']<min_bytes for r in records),
                'excluded_exact_duplicates':sum(r['text_bytes']>=min_bytes for r in records)-len(unique),
                'text_bytes':total, 'target_bytes':target, 'target_reached':total>=target, 'min_article_bytes':min_bytes,
                'requests_this_run':requests, 'theme_counts':dict(Counter(r['theme'] for r in unique)),
                'revisions':[{'page_id':r['page_id'],'revision_id':r['revision_id'],'sha256':r['sha256']} for r in unique],
                'files':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ('articles.jsonl','corpus_preview.txt','candidates.json','ATTRIBUTION.txt')},
                'stage':'raw acquisition, NOT a validated training corpus'}
    dump(root/'manifest.json', manifest)
    return manifest


def run(args):
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    client = Client(args.delay)
    config = load(args.config)
    config_hash = sha(json.dumps(config, ensure_ascii=False, sort_keys=True))
    queue_file = root/'candidates.json'
    if queue_file.exists():
        saved = load(queue_file)
        if saved['config_sha256'] != config_hash:
            raise ValueError('Config changed. Use a new --out directory.')
        candidates = saved['candidates']
    else:
        candidates = discover(client, config)
        dump(queue_file, {'config_sha256':config_hash, 'discovered_at_utc':now(), 'candidates':candidates})
    existing = export(root, candidates, args.target_bytes, args.min_article_bytes, client.requests)
    total = existing['text_bytes']
    seen = {r['sha256'] for r in existing['revisions']}
    accepted = existing['accepted_documents']
    fetched = 0
    try:
        for c in candidates:
            if total >= args.target_bytes or (args.max_new_pages and fetched >= args.max_new_pages):
                break
            path = root/'pages'/f"{c['page_id']}.json"
            if path.exists():
                continue
            try:
                parsed = client.get(action='parse', pageid=c['page_id'], prop='text|revid|categories', disableeditsection=1)['parse']
            except ApiError as err:
                if err.code not in {'missingtitle','nosuchpageid','invalidpageid'}:
                    raise
                print(f"Skipping unavailable page {c['page_id']}: {err}", flush=True)
                continue
            r = make_record(c, parsed)
            dump(path, r)
            fetched += 1
            if r['text_bytes'] >= args.min_article_bytes and r['sha256'] not in seen:
                total += r['text_bytes']
                accepted += 1
                seen.add(r['sha256'])
            print(f"{accepted} accepted | {total:,} bytes | {r['title']}", flush=True)
    finally:
        summary = export(root, candidates, args.target_bytes, args.min_article_bytes, client.requests)
        print(json.dumps({k:v for k,v in summary.items() if k not in {'revisions','files'}}, ensure_ascii=True, indent=2), flush=True)
    return 0 if summary['target_reached'] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/football_sources.json')
    p.add_argument('--out', type=Path, default=ROOT/'data/raw/football')
    p.add_argument('--target-bytes', type=int, default=3_000_000)
    p.add_argument('--min-article-bytes', type=int, default=1000)
    p.add_argument('--delay', type=float, default=1.5)
    p.add_argument('--max-new-pages', type=int, default=0, help='Optional per-invocation limit; 0 is unlimited')
    args = p.parse_args()
    if args.target_bytes < 1 or args.min_article_bytes < 1 or args.delay < 1 or args.max_new_pages < 0:
        p.error('Positive sizes, delay >= 1 second, nonnegative max-new-pages required')
    try:
        return run(args)
    except KeyboardInterrupt:
        print('Interrupted; saved snapshots can be resumed.', file=sys.stderr)
        return 130
    except Exception as err:
        print(f'Acquisition failed: {err}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
