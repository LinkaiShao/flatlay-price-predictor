"""Check embed_query/embed_brand reproduce the evaluated single-vector scores on a few real test brands."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, numpy as np, collections
sys.path.insert(0, ROOT + '/scripts'); sys.path.insert(0, ROOT + '/hf')
from common import items; from PIL import Image
from flatlay_matcher import BrandMatcher, _l2
m = BrandMatcher(ROOT + '/hf/siglip2-so400m-ft12')
it = items('test', 'no_logo'); by = collections.defaultdict(list)
for r in it: by[r['brand_norm']].append(r)
bs = sorted(by)[:8]; P = []; Q = []; Y = []
for j, b in enumerate(bs):
    rows = by[b]; P.append(m.embed_brand([Image.open(r['path']) for r in rows[:5]], name=rows[0]['brand']))
    q = [Image.open(r['path']) for r in rows[5:11]]; Q.append(m.embed_query(q)); Y += [j] * len(q)
Q = np.concatenate(Q); S = Q @ np.stack(P).T
print('dims', Q.shape, np.stack(P).shape, '| 8-way acc on 48 queries', ((S.argmax(1) == np.array(Y)).mean() * 100).round(1))
