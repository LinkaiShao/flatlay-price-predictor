"""Resize every image in the dataset to the 576x768 spec (3:4), save as JPEG q92.
Usage: python -I resize_cache.py <dataset_dir> <out_dir>"""
import os, sys, csv
from multiprocessing import Pool
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
W, H = 576, 768
def job(rel):
    dst = os.path.join(out, os.path.splitext(rel)[0] + '.jpg')
    if os.path.exists(dst): return 0
    try:
        im = Image.open(os.path.join(src, rel)); im.draft('RGB', (W * 2, H * 2)); im = im.convert('RGB')
        im = im.resize((W, H), Image.BICUBIC, reducing_gap=2.0)
        os.makedirs(os.path.dirname(dst), exist_ok=True); im.save(dst, quality=92)
        return 0
    except Exception as e:
        print('ERR', rel, e, flush=True); return 1
if __name__ == '__main__':
    rels = []
    for r in csv.DictReader(open(os.path.join(src, 'manifest.csv'))):
        rels += [x for x in (r['with_logo'], r['no_logo']) if x]
    print('images', len(rels), flush=True)
    errs = 0
    with Pool(46) as p:
        for i, e in enumerate(p.imap_unordered(job, rels, chunksize=64)):
            errs += e
            if i % 10000 == 0: print('done', i, flush=True)
    print('FINISHED errors', errs, flush=True)
