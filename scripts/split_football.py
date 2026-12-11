#!/usr/bin/env python3
"""Validate reviewed corpus and create reproducible document-level splits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import clean_football as c

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('train', 'val', 'test')
RATIOS = (90, 5, 5)
CLEAN_FILES = ('articles.jsonl', 'decisions.jsonl', 'review.jsonl', 'corpus_clean.txt', 'ATTRIBUTION.txt')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_clean(raw, clean, config, minimum):
    policy = c.load(config)
    c.validate_policy(policy)
    m = c.load(clean / 'manifest.json')
    require(set(m['files']) == set(CLEAN_FILES), 'Unexpected clean file inventory')
    for name in CLEAN_FILES:
        require(c.digest((clean / name).read_bytes()) == m['files'][name], 'Clean file hash mismatch: ' + name)
    records, raw_m = c.read_raw(raw)
    require(m['raw_manifest_sha256'] == c.digest((raw / 'manifest.json').read_bytes()), 'Raw manifest mismatch')
    require(m['raw_articles_sha256'] == raw_m['files']['articles.jsonl'], 'Raw articles mismatch')
    require(m['policy_sha256'] == c.digest(c.encoded_json(policy)) and m['policy'] == policy, 'Cleaning policy mismatch')
    expected, audit, _ = c.process(records, policy, 1)
    require(c.jsonl(expected) == (clean / 'articles.jsonl').read_bytes(), 'Cleaning replay mismatch')
    require(c.jsonl(audit) == (clean / 'decisions.jsonl').read_bytes(), 'Decision replay mismatch')
    require(c.jsonl([a for a in audit if a['decision'] == 'review']) == (clean / 'review.jsonl').read_bytes(), 'Review replay mismatch')
    require(('\n\n'.join(r['text'] for r in expected) + ('\n' if expected else '')).encode('utf-8') == (clean / 'corpus_clean.txt').read_bytes(), 'Clean text mismatch')
    count, size = len(expected), sum(r['text_bytes'] for r in expected)
    require(count == m['accepted_documents'] and size == m['clean_text_bytes'], 'Clean count/size mismatch')
    require(len(records) == m['raw_documents'] and raw_m['text_bytes'] == m['raw_text_bytes'], 'Raw count/size mismatch')
    require(dict(Counter(a['decision'] for a in audit)) == m['decision_counts'], 'Decision count mismatch')
    require(dict(Counter(r['theme'] for r in expected)) == m['theme_counts'], 'Theme count mismatch')
    require(count >= 3 and size >= minimum, 'Corpus below minimum size or count')
    require(len({r['page_id'] for r in expected}) == count and len({r['revision_id'] for r in expected}) == count and len({r['sha256'] for r in expected}) == count, 'Duplicate ID or hash')
    return expected, m, policy


def counts(n):
    require(n >= 3, 'At least three documents required')
    values = [n*r//100 for r in RATIOS]
    for i in sorted(range(3), key=lambda i: (-(n*RATIOS[i]%100), i))[:n-sum(values)]:
        values[i] += 1
    for i in (1, 2):
        if not values[i]:
            values[0] -= 1
            values[i] = 1
    require(min(values) > 0 and sum(values) == n, 'Invalid partition sizes')
    return tuple(values)


def partition(records, seed, trials):
    """Fixed counts; deterministic SHA-256 ranks; minimize byte imbalance, then prefer theme diversity."""
    records = sorted(records, key=lambda r: r['page_id'])
    ntrain, nval, ntest = counts(len(records))
    total = sum(r['text_bytes'] for r in records)
    themes = {r['theme'] for r in records}
    best = None
    for trial in range(trials):
        ordered = sorted(records, key=lambda r: (hashlib.sha256(f"{seed}:{trial}:{r['page_id']}".encode('ascii')).digest(), r['page_id']))
        val, test, train = ordered[:nval], ordered[nval:nval+ntest], ordered[nval+ntest:]
        if {r['theme'] for r in train} != themes:
            continue
        sizes = [sum(r['text_bytes'] for r in part) for part in (train, val, test)]
        # Integer score = sum absolute byte-ratio deviations; no floating point ties.
        imbalance = sum(abs(100*s - ratio*total) for s, ratio in zip(sizes, RATIOS))
        diversity = len({r['theme'] for r in val}) + len({r['theme'] for r in test})
        key = (imbalance, -diversity, trial)
        if best is None or key < best[0]:
            best = (key, (train, val, test))
    require(best is not None, 'No split retains all themes in train; increase trials or review corpus')
    return {name: sorted(part, key=lambda r: r['page_id']) for name, part in zip(NAMES, best[1])}, best[0][2]


def check_leakage(parts, policy):
    ids, revs, hashes = set(), set(), set()
    entries = []
    for name in NAMES:
        for r in parts[name]:
            require(r['page_id'] not in ids and r['revision_id'] not in revs and r['sha256'] not in hashes, 'Duplicate document across or within splits')
            ids.add(r['page_id']); revs.add(r['revision_id']); hashes.add(r['sha256'])
            entries.append((name, r['page_id'], c.shingles(r['text'], policy['shingle_words'])))
    max_j, max_containment, pairs = 0.0, 0.0, 0
    most_similar = None
    for i, (a, aid, x) in enumerate(entries):
        for b, bid, y in entries[i+1:]:
            if a == b:
                continue
            pairs += 1
            inter = len(x & y)
            union = len(x)+len(y)-inter
            j = inter/union if union else 0.0
            containment = inter/min(len(x),len(y)) if x and y else 0.0
            require(j < policy['jaccard_threshold'], f'Near duplicate across splits: {aid}/{bid}')
            if j > max_j:
                max_j, most_similar = j, [aid,bid]
            max_containment = max(max_containment, containment)
    return {'cross_split_pairs_checked':pairs,'max_cross_split_jaccard':max_j,'most_similar_page_ids':most_similar,
            'max_cross_split_containment':max_containment,'exact_duplicates':0,'near_duplicates_above_or_equal_threshold':0,
            'jaccard_threshold':policy['jaccard_threshold'],'shingle_words':policy['shingle_words']}


def export_parts(parts):
    outputs, stats = {}, {}
    for name in NAMES:
        rows = parts[name]
        content = bytearray()
        offsets = ['page_id\trevision_id\tstart_byte\tlength_bytes\tsha256']
        for r in rows:
            if content:
                content.extend(b'\n\n')
            data = r['text'].encode('utf-8')
            start = len(content)
            content.extend(data)
            offsets.append(f"{r['page_id']}\t{r['revision_id']}\t{start}\t{len(data)}\t{r['sha256']}")
            require(c.digest(content[start:start+len(data)]) == r['sha256'], 'Offset hash mismatch')
        outputs[name+'.txt'] = bytes(content)
        outputs[name+'.offsets.tsv'] = ('\n'.join(offsets)+'\n').encode('utf-8')
        outputs[name+'.jsonl'] = c.jsonl(rows)
        stats[name] = {'documents':len(rows), 'text_bytes':sum(r['text_bytes'] for r in rows),
                       'file_bytes':len(content),'theme_counts':dict(Counter(r['theme'] for r in rows)),
                       'page_ids':[r['page_id'] for r in rows]}
    return outputs, stats


def run(args):
    raw, clean, out = (p.resolve() for p in (args.raw,args.clean,args.out))
    for source in (raw,clean):
        require(out != source and out not in source.parents and source not in out.parents, 'Input/output overlap')
    records, m, policy = read_clean(raw, clean, args.config, args.minimum_bytes)
    parts, trial = partition(records,args.seed,args.trials)
    leakage = check_leakage(parts, policy)
    outputs, stats = export_parts(parts)
    total = m['clean_text_bytes']
    for name in NAMES:
        stats[name]['document_percent'] = 100*stats[name]['documents']/len(records)
        stats[name]['text_percent'] = 100*stats[name]['text_bytes']/total
    require(sum(s['documents'] for s in stats.values())==len(records) and sum(s['text_bytes'] for s in stats.values())==total, 'Split totals mismatch')
    outputs['ATTRIBUTION.txt'] = (clean/'ATTRIBUTION.txt').read_bytes()
    outputs['document_index.jsonl'] = c.jsonl([dict(split=name, **{k:r[k] for k in ('page_id','revision_id','title','theme','text_bytes','sha256')}) for name in NAMES for r in parts[name]])
    manifest = {'schema_version':1,'stage':'validated document split; tokenization pending', 'seed':args.seed,'trials':args.trials,'selected_trial':trial,
                'target_document_ratios':dict(zip(NAMES,RATIOS)), 'minimum_bytes':args.minimum_bytes,
                'algorithm':'sha256 rank by seed:trial:page_id; minimize absolute byte-ratio deviation, then maximize held-out theme diversity; all themes in train',
                'input_clean_manifest_sha256':c.digest((clean/'manifest.json').read_bytes()),'input_clean_articles_sha256':m['files']['articles.jsonl'],
                'input_raw_manifest_sha256':m['raw_manifest_sha256'],'policy_sha256':m['policy_sha256'],'documents':len(records),'text_bytes':total,
                'splits':stats,'leakage_checks':leakage,'files':{n:c.digest(data) for n,data in outputs.items()},
                'boundary_policy':'UTF-8 byte ranges in offsets.tsv; separator LF LF not part of any document; BPE learns train ranges only, no cross-document merges',
                'limitations':['Checks document identity, exact hashes and whole-document shingle Jaccard; not proof of absence of shared passages or factual errors.', 'Few held-out articles; metrics may be sensitive to topic and length.']}
    outputs['manifest.json'] = c.encoded_json(manifest)
    if args.verify_only or out.exists():
        require(out.is_dir(), 'Output directory missing')
        require(set(p.name for p in out.iterdir())==set(outputs), 'Output inventory mismatch; use a fresh output directory')
        for name,data in outputs.items():
            require((out/name).read_bytes()==data, 'Output mismatch: '+name)
        print('PASS: all output bytes reproduced',file=sys.stderr)
    else:
        out.mkdir(parents=True,exist_ok=False)
        for name,data in outputs.items():
            c.atomic_write(out/name,data)
    print(json.dumps(manifest,ensure_ascii=True,indent=2))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw/football')
    p.add_argument('--clean',type=Path,default=ROOT/'data/processed/football_clean_reviewed')
    p.add_argument('--config',type=Path,default=ROOT/'configs/football_cleaning_reviewed.json')
    p.add_argument('--out',type=Path,default=ROOT/'data/processed/football_small_v1')
    p.add_argument('--seed',type=int,default=1337)
    p.add_argument('--trials',type=int,default=4096)
    p.add_argument('--minimum-bytes',type=int,default=2_000_000)
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    if args.trials<1 or args.minimum_bytes<1:
        p.error('Positive trials and minimum bytes required')
    try:
        return run(args)
    except Exception as e:
        print('Split failed: '+str(e),file=sys.stderr)
        return 1

if __name__=='__main__':
    sys.exit(main())
