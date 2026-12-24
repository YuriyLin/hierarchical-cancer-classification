import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_hashes(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        exact = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        low = dctn(np.asarray(rgb.convert('L').resize((32, 32)), dtype=float), norm='ortho')[:8, :8]
        bits = low > np.median(low.ravel()[1:])
        phash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
    return exact, phash


class BKTree:
    """Exact radius search in 64-bit Hamming space."""
    def __init__(self):
        self.root = None

    def insert(self, value, index):
        node = self.root
        if node is None:
            self.root = (value, index, {})
            return
        while True:
            distance = (node[0] ^ value).bit_count()
            if distance not in node[2]:
                node[2][distance] = (value, index, {})
                return
            node = node[2][distance]

    def query(self, value, radius):
        stack = [self.root] if self.root else []
        while stack:
            v, index, children = stack.pop()
            d = (v ^ value).bit_count()
            if d <= radius:
                yield index
            stack.extend(child for k, child in children.items() if d-radius <= k <= d+radius)


def prepare(root, output, seed=42, groups_csv=None, radius=4, expected_classes=26):
    root, output = Path(root).resolve(), Path(output)
    if not 0 <= radius <= 8:
        raise ValueError('pHash radius must be between 0 and 8')
    if output.exists():
        raise ValueError(f'{output} exists; use a new manifest path to preserve fixed splits')
    files = sorted(p for p in root.rglob('*') if p.suffix.lower() in EXTENSIONS and p.is_file())
    labels = sorted({str(p.parent.relative_to(root)) for p in files})
    if len(labels) != expected_classes:
        raise ValueError(f'Expected {expected_classes} classes, found {len(labels)}: {labels}')
    supplied = {}
    if groups_csv:
        with open(groups_csv, newline='') as f:
            for row in csv.DictReader(f):
                if not row['group_id'] or row['path'] in supplied:
                    raise ValueError('Empty or duplicate group metadata')
                supplied[row['path']] = row['group_id']
    records, exacts, duplicates = [], {}, []
    for i, path in enumerate(files):
        rel = path.relative_to(root).as_posix()
        if groups_csv and rel not in supplied:
            raise ValueError(f'Missing source group: {rel}')
        label = str(path.parent.relative_to(root))
        exact, phash = image_hashes(path)  # Corrupt files fail loudly.
        record = dict(path=rel, label=label, target=labels.index(label), sha256=digest(path),
                      pixel_hash=exact, phash=f'{phash:016x}', source_group=supplied.get(rel, ''))
        # Keep duplicate records until grouping so all supplied source links survive.
        records.append(record)
        if exact in exacts:
            other = records[exacts[exact]]
            if other['label'] != label:
                raise ValueError(f'Identical pixels have conflicting labels: {other["path"]}, {rel}')
            duplicates.append(rel)
        else:
            exacts[exact] = i
    parents = list(range(len(records)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def union(i, j):
        parents[find(j)] = find(i)
    tree, sources, hashes, pairs, pair_count = BKTree(), {}, {}, [], 0
    for i, r in enumerate(records):
        value = int(r['phash'], 16)
        for j in tree.query(value, radius):
            union(i, j)
            pair_count += 1
            if len(pairs) < 10000:
                pairs.append([r['path'], records[j]['path']])
        # One tree node per distinct perceptual hash avoids zero-distance chains.
        if value not in hashes:
            tree.insert(value, i)
            hashes[value] = i
        if r['source_group']:
            source = r['source_group']
            if source in sources:
                union(i, sources[source])
            sources[source] = i
    for i, r in enumerate(records):
        r['group'] = str(find(i))
    records = [r for i, r in enumerate(records) if exacts[r['pixel_hash']] == i]
    groups_by_label = defaultdict(set)
    for r in records:
        groups_by_label[r['label']].add(r['group'])
    if any(len(g) < 5 for g in groups_by_label.values()):
        raise ValueError('Need >=5 independent groups per class for 60/20/20 split; download more images')
    y = [r['target'] for r in records]
    groups = [r['group'] for r in records]
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for fold, (_, indices) in enumerate(folds.split(np.zeros(len(y)), y, groups)):
        for i in indices:
            records[i]['split'] = 'test' if fold == 0 else 'val' if fold == 1 else 'train'
    for split in ('train', 'val', 'test'):
        if len({r['target'] for r in records if r['split'] == split}) != len(labels):
            raise ValueError(f'{split} missing classes after grouping; obtain more independent data')
    payload = dict(seed=seed, classes=labels, split_ratio='60/20/20 (group-stratified approximation)',
                   phash_radius=radius, source_groups_provided=bool(groups_csv), records=records,
                   audit={'original_images':len(files), 'exact_duplicates_removed':len(duplicates),
                          'duplicate_paths':duplicates, 'near_pairs':pairs, 'near_pair_count':pair_count,
                          'counts':{s:dict(Counter(r['label'] for r in records if r['split']==s))
                                    for s in ('train','val','test')},
                          'limitation':'pHash cannot guarantee patient/source separation without verified group metadata.'})
    validate(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    return payload


def validate(manifest):
    seen = {key:{} for key in ('path','pixel_hash','group','source_group')}
    for r in manifest['records']:
        if r['split'] not in {'train','val','test'}:
            raise ValueError('Unknown split')
        if manifest['classes'][r['target']] != r['label']:
            raise ValueError('Class mapping mismatch')
        for key, mapping in seen.items():
            value = r[key]
            if key == 'source_group' and not value:
                continue
            if value in mapping and (key == 'path' or mapping[value] != r['split']):
                raise ValueError(f'Leakage or repeated record: {key}={value}')
            mapping[value] = r['split']


def load_manifest(path, root):
    manifest = json.loads(Path(path).read_text())
    validate(manifest)
    root = Path(root).resolve()
    for r in manifest['records']:
        file = (root / r['path']).resolve()
        if not file.is_relative_to(root) or digest(file) != r['sha256']:
            raise ValueError(f'Image changed or invalid path: {r["path"]}')
    return manifest
