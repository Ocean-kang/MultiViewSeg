"""Pure data-side protocol; no alignment or model changes."""
from collections import Counter
import hashlib
import json
import random
from pathlib import Path
from PIL import Image

ARMS = ('disjoint', 'full', 'cross_dataset')
BENCHMARKS = ('voc20', 'voc21', 'context59', 'context60', 'ade150', 'coco_stuff171', 'cityscapes')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def rng(seed, stream):
    return random.Random(int(digest([seed, stream])[:16], 16))


def shuffled(items, seed, stream):
    items = list(items)
    rng(seed, stream).shuffle(items)
    return items


def rgb_hash(path):
    # Exact decoded RGB equality, independent of file metadata/encoding.
    with Image.open(path) as im:
        im = im.convert('RGB')
        h = hashlib.sha256(f'{im.width}x{im.height}:RGB:'.encode())
        h.update(im.tobytes())
    return h.hexdigest()


def caption_key(row):
    return digest(sorted(' '.join(c.casefold().split()) for c in row['captions']))


def sample_clean(candidates, n, seed, stream, fingerprint, forbidden_hashes,
                 forbidden_ids=(), group_key=None, forbidden_groups=()):
    """Random ordering then rejection of declared duplicates; no semantic labels used."""
    seen_hashes, seen_ids, groups = set(forbidden_hashes), set(forbidden_ids), set(forbidden_groups)
    chosen, counts, examples = [], Counter(), {}
    for row in shuffled(candidates, seed, stream):
        key = str(row['image_id'])
        reason = None
        if key in seen_ids:
            reason = 'forbidden_or_duplicate_id'
        elif group_key is not None and group_key(row) in groups:
            reason = 'duplicate_caption_group'
        else:
            fp = fingerprint(row)
            if fp in seen_hashes:
                reason = 'forbidden_or_duplicate_rgb'
        if reason:
            counts[reason] += 1
            if len(examples.setdefault(reason, [])) < 20:
                examples[reason].append(key)
            continue
        chosen.append({**row, 'rgb_sha256': fp})
        seen_hashes.add(fp)
        seen_ids.add(key)
        if group_key is not None:
            groups.add(group_key(row))
        if len(chosen) == n:
            break
    if len(chosen) != n:
        raise ValueError(f'{stream}: only {len(chosen)}/{n} eligible rows; rejections={dict(counts)}')
    return chosen, {'selected': n, 'rejected': dict(counts), 'examples': examples}


def arm_rows(a, b, ade, seed):
    # B's text order is literally shared by all arms; full's image order independent.
    text = shuffled(b, seed, 'text-B-order')
    return {'coco_a': shuffled(a, seed, 'vision-A-order'),
            'coco_b': shuffled(b, seed, 'vision-B-order'),
            'ade': shuffled(ade, seed, 'vision-ADE-order'), 'text_b': text}


def benchmark_config(ds):
    if ds not in BENCHMARKS:
        raise ValueError(ds)
    return Path('src/ovss/configs') / (f'{ds}.json' if ds in ('voc20', 'voc21') else f'{ds}.local.json')
