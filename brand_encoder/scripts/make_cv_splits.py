"""3-fold brand-grouped cross-validation over the 213 eval brands (val+test pooled).
Fold k: eval = 1/3 of those brands (size-stratified); train = original train brands + the other 2/3.
Writes data/splits/cv{k}_train.csv, cv{k}_eval.csv, cv{k}_eval_support_5shot.csv, cv{k}_eval_query.csv."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import csv, random, collections, os, zlib
S = ROOT + '/data/splits'; NF = 3
rd = lambda n: list(csv.DictReader(open(f'{S}/{n}.csv')))
train, ev = rd('train'), rd('val') + rd('test')
by = collections.defaultdict(list)
for r in ev: by[r['brand_norm']].append(r)
brands = sorted(by, key=lambda b: (-len(by[b]), b)); fold = {}
rng = random.Random(0)
for i in range(0, len(brands), NF):          # size-stratified: each consecutive group of 3 brands spread over the 3 folds
    grp = brands[i:i + NF]; f = list(range(NF)); rng.shuffle(f)
    for b, k in zip(grp, f): fold[b] = k
cols = list(train[0].keys())
def write(name, rows, extra=()):
    with open(f'{S}/{name}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols + list(extra), extrasaction='ignore'); w.writeheader(); w.writerows(rows)
for k in range(NF):
    evb = [b for b in brands if fold[b] == k]
    write(f'cv{k}_train', train + [r for b in brands if fold[b] != k for r in by[b]])
    rows, sup, qry = [], [], []
    for b in sorted(evb):
        items = sorted(by[b], key=lambda r: (r['source'], r['sku'])); random.Random(zlib.crc32(b.encode()) + 17 * k).shuffle(items)
        rows += items; sup += [{**r, 'shot_rank': i} for i, r in enumerate(items[:5])]; qry += items[5:]
    write(f'cv{k}_eval', rows); write(f'cv{k}_eval_support_5shot', sup, ('shot_rank',)); write(f'cv{k}_eval_query', qry)
    print(f'fold {k}: eval {len(evb)} brands / {len(rows)} items | train {len(train) + sum(len(by[b]) for b in brands if fold[b] != k)} items')
