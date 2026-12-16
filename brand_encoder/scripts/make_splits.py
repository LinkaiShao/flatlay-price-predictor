"""Brand-disjoint train/val/test split for open-set brand clustering + 1-to-5-shot matching.
Usage: python3 -I make_splits.py <dataset_dir> <out_dir>
"""
import csv, collections, os, random, re, sys, json

src, out = sys.argv[1], sys.argv[2]
SEED, MIN_EVAL, VAL_FRAC, TEST_FRAC, SHOTS = 0, 10, 0.10, 0.15, 5
rng = random.Random(SEED)

rows = list(csv.DictReader(open(os.path.join(src, 'manifest.csv'))))

def norm_brand(b):
    b = b.strip().lower()
    b = re.sub(r'\s+(kids|junior|baby|enfant|bambino|teen)$', '', b)
    return re.sub(r'\s+', ' ', b)

for r in rows:
    r['brand_norm'] = norm_brand(r['brand'])
cnt = collections.Counter(r['brand_norm'] for r in rows)

# eligible brands (>= MIN_EVAL items) are stratified by size bin and split; small brands -> train
eligible = sorted(b for b, n in cnt.items() if n >= MIN_EVAL)
bins = collections.defaultdict(list)
for b in eligible:
    n = cnt[b]; bins[0 if n < 20 else 1 if n < 50 else 2 if n < 200 else 3].append(b)
split_of = {b: 'train' for b in cnt}
for k in sorted(bins):
    bs = bins[k]; rng.shuffle(bs)
    nt, nv = round(len(bs) * TEST_FRAC), round(len(bs) * VAL_FRAC)
    for b in bs[:nt]: split_of[b] = 'test'
    for b in bs[nt:nt + nv]: split_of[b] = 'val'

for r in rows:
    r['split'] = split_of[r['brand_norm']]

os.makedirs(out, exist_ok=True)
fields = list(rows[0].keys())
def write(name, rs, extra=()):
    with open(os.path.join(out, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields + list(extra)); w.writeheader(); w.writerows(rs)
write('manifest_with_split.csv', rows)
for s in ('train', 'val', 'test'):
    write(f'{s}.csv', [r for r in rows if r['split'] == s])

# fixed few-shot protocol for val/test: per brand, 5 support items (1-shot = rank 0), rest are queries
for s in ('val', 'test'):
    by = collections.defaultdict(list)
    for r in rows:
        if r['split'] == s: by[r['brand_norm']].append(r)
    sup, qry = [], []
    for b in sorted(by):
        items = sorted(by[b], key=lambda r: (r['source'], r['sku'])); rng.shuffle(items)
        for i, r in enumerate(items[:SHOTS]): sup.append({**r, 'shot_rank': i})
        qry += items[SHOTS:]
    write(f'{s}_support_{SHOTS}shot.csv', sup, extra=('shot_rank',))
    write(f'{s}_query.csv', qry)

# hardlinked folder view: <out>/images/<split>/<type>/<with_logo|no_logo>/<file>
n_links = 0
for r in rows:
    for col in ('with_logo', 'no_logo'):
        rel = r[col]
        if not rel: continue
        dst = os.path.join(out, 'images', r['split'], rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            os.link(os.path.join(src, rel), dst); n_links += 1

# sanity checks + stats
bs = {s: {r['brand_norm'] for r in rows if r['split'] == s} for s in ('train', 'val', 'test')}
assert not (bs['train'] & bs['test']) and not (bs['train'] & bs['val']) and not (bs['val'] & bs['test'])
stats = {s: {'items': sum(r['split'] == s for r in rows), 'brands': len(bs[s]),
             'images': sum(bool(r['with_logo']) + bool(r['no_logo']) for r in rows if r['split'] == s),
             'by_type': dict(collections.Counter(r['type'] for r in rows if r['split'] == s)),
             'by_source': dict(collections.Counter(r['source'] for r in rows if r['split'] == s))}
         for s in ('train', 'val', 'test')}
stats['config'] = dict(seed=SEED, min_items_for_eval_brand=MIN_EVAL, val_frac=VAL_FRAC, test_frac=TEST_FRAC, shots=SHOTS)
stats['brands_raw'], stats['brands_norm'], stats['hardlinks_created'] = len({r['brand'] for r in rows}), len(cnt), n_links
json.dump(stats, open(os.path.join(out, 'split_stats.json'), 'w'), indent=1)
print(json.dumps(stats, indent=1))
