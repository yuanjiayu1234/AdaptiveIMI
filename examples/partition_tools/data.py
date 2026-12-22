"""Document-disjoint calibration manifests from local, provenance-tagged sources."""
import csv
import hashlib
import json
import random
import re
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def canonical_title(title):
    words = re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKD',title).lower().replace("'",''))
    if words and words[0] in {'the','a','an'}:words=words[1:]
    return ' '.join(words)


def work_groups(titles):
    """Union all title aliases attached to a bid; identical normalized titles share a work."""
    parent={bid:bid for bid in titles}
    def find(bid):
        while parent[bid]!=bid:
            parent[bid]=parent[parent[bid]];bid=parent[bid]
        return bid
    owners={}
    for bid,names in sorted(titles.items()):
        for name in sorted(names):
            if not name:raise ValueError('empty BookSum work title')
            if name in owners:
                a,b=find(bid),find(owners[name]);parent[max(a,b)]=min(a,b)
            owners[name]=bid
    return {bid:'booksum_work:'+find(bid) for bid in titles}


def source_documents(root):
    root = Path(root)
    csv.field_size_limit(100_000_000)
    books = defaultdict(dict)
    titles = defaultdict(set)
    with (root / 'booksum/train.csv').open() as handle:
        for row in csv.DictReader(handle):
            title = row['summary_path'].split('/')[2]
            titles[row['bid']].add(canonical_title(title))
            text = row['chapter'].strip()
            if text:
                books[row['bid']][row['chapter_path']] = text
    groups = work_groups(titles)
    for book, chapters in sorted(books.items()):
        yield dict(source='booksum', source_split='train', document_id='booksum:' + book, split_group=groups[book], work_titles=sorted(titles[book]),
                   text='\n\n'.join(chapters[k] for k in sorted(chapters)))
    nolima_root = root / 'nolima'
    if not nolima_root.exists():
        nolima_root = root / 'NoLiMa'
    for path in sorted((nolima_root / 'haystack/rand_shuffle').glob('rand_book_*.txt')):
        yield dict(source='nolima', source_split='haystack_rand_shuffle',
                   document_id='nolima:' + path.stem, split_group='nolima_shared_haystack_pool', text=path.read_text())
    with zipfile.ZipFile(root / 'babilong/data/tasks_1-20_v1-2.zip') as archive:
        for name in sorted(archive.namelist()):
            if '/en-10k/' in name and name.endswith('_train.txt'):
                text = '\n'.join(line.split('\t')[0] for line in archive.read(name).decode().splitlines())
                yield dict(source='babilong', source_split='train', document_id='babilong:' + name, text=text)


def independence_group(record):
    if record.get('source') == 'nolima' and record.get('source_split') == 'haystack_rand_shuffle':
        return 'nolima_shared_haystack_pool'
    return record.get('split_group', record['document_id'])


def split_documents(documents, seed):
    sources = defaultdict(lambda: defaultdict(list))
    for document in documents:
        sources[document['source']][independence_group(document)].append(document)
    result = {key: [] for key in ('train', 'validation', 'test')}
    for source, grouped in sorted(sources.items()):
        groups = sorted(grouped)
        if source == 'nolima':
            for group in groups:
                result['train'].extend(sorted(grouped[group],key=lambda row:row['document_id']))
            continue
        if len(groups) < 3:
            raise ValueError(f'{source} has only {len(groups)} independent source group(s); '
                             'overlapping shuffled files cannot form train/validation/test splits')
        random.Random(f'{seed}:{source}').shuffle(groups)
        n = max(1, len(groups) // 5)
        for split, subset in [('test', groups[:n]), ('validation', groups[n:2*n]), ('train', groups[2*n:])]:
            for group in subset:
                result[split].extend(sorted(grouped[group], key=lambda row: row['document_id']))
    return result


def prepare(root, output, seed=0, chunk_chars=600_000, min_chars=32_000):
    if chunk_chars < min_chars or min_chars < 1:
        raise ValueError('require chunk_chars >= min_chars > 0')
    output = Path(output)
    splits = split_documents(source_documents(root), seed)
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    seen = set()
    fingerprints = {}
    for split, docs in splits.items():
        values = set()
        for doc in docs:
            words = doc['text'].split()
            for start in range(0, max(0,len(words)-15),16):
                values.add(hashlib.blake2b(' '.join(words[start:start+16]).encode(),digest_size=16).digest())
        fingerprints[split] = values
    overlap = {f'{a}/{b}':len(fingerprints[a] & fingerprints[b])
               for a,b in [('train','validation'),('train','test'),('validation','test')]}
    (output / '_manifest.json').write_text(json.dumps(dict(usage='review_required', protocol='paper_mse_training_only_nolima'),indent=2))
    (output / 'overlap-audit.json').write_text(json.dumps(dict(
        method='16-word fingerprints, stride 16; screening only, not proof of independence',
        shared_fingerprints=overlap, status='review_required',
        task_quality_accepted=False),indent=2))
    seen = set()
    for split, docs in splits.items():
        counts[split] = defaultdict(int)
        with (output / f'{split}.jsonl').open('x') as handle:
            for doc in docs:
                for start in range(0, len(doc['text']), chunk_chars):
                    text = doc['text'][start:start+chunk_chars]
                    sha = digest(text)
                    if len(text) < min_chars or sha in seen:
                        continue
                    seen.add(sha)
                    record = {k: v for k, v in doc.items() if k != 'text'}
                    record.update(id=f"{doc['document_id']}:{start}", split=split, prompt=text,
                                  sha256=sha, char_start=start, char_end=start+len(text))
                    handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                    counts[split][doc['source']] += 1
    (output / 'manifest.json').write_text(json.dumps(dict(seed=seed, counts=counts,
        chunk_chars=chunk_chars, min_chars=min_chars, source_root=str(Path(root).resolve()),
        notes=['NoLiMa is local haystack, NOT an asserted official training split.',
               'BABILong local archive contains bAbI training stories; no long-context noise generator.',
               'BookSum grouped by normalized work title and bid aliases; NoLiMa overlap pool training-only; bAbI by task file.']), indent=2))
    return counts


def read_records(path, limit=0):
    path = Path(path).resolve()
    for parent in path.parents:
        manifest = parent / '_manifest.json'
        if manifest.is_file():
            if json.loads(manifest.read_text()).get('usage') in {'invalidated','review_required'}:
                raise ValueError(f'invalidated or review_required calibration data: {parent}')
            break
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    seen = set()
    for row in records:
        if not row.get('prompt') or row['id'] in seen:
            raise ValueError('nonempty prompts and unique IDs required')
        if row.get('sha256') != digest(row['prompt']):
            raise ValueError('prompt hash mismatch')
        if row.get('source') not in {'booksum', 'nolima', 'babilong'}:
            raise ValueError('calibration source is not allowed')
        expected = 'haystack_rand_shuffle' if row['source']=='nolima' else 'train'
        if row.get('source_split') != expected:
            raise ValueError('calibration source split is not allowed')
        seen.add(row['id'])
    # Round robin sources, so small smokes do not silently use only one dataset.
    groups = defaultdict(list)
    for row in records:
        groups[row['source']].append(row)
    balanced = []
    for i in range(max((len(v) for v in groups.values()), default=0)):
        for source in sorted(groups):
            if i < len(groups[source]):
                balanced.append(groups[source][i])
    return balanced[:limit] if limit else balanced


def assert_disjoint(*datasets):
    documents, hashes = set(), set()
    for dataset in datasets:
        current = {independence_group(r) for r in dataset}
        content = {r['sha256'] for r in dataset}
        if documents & current or hashes & content:
            raise ValueError('document/content/overlap-group leakage across splits')
        documents |= current
        hashes |= content
