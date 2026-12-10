"""Blind descriptions and free-prose one-step comparator. The two arms use identical pixels."""
import argparse
import json
from pathlib import Path
from core import compact
from inputs import records
from vision import photo, extract, QUESTIONS
from vlm import LocalVLM

NAIVE = ("Write a short explanation of this garment's model price for a shopper. Describe the cut, tailoring, fasteners and surface where visible, and state the limits of fiber identification. "
         "Compare the prediction with the category reference. Give the 80% range when available, brand status, factors in order of absolute effect with exact signed dollar changes, "
         "and the direction and size of any logo-masking effect. Never attach a dollar amount to a specific visible detail. Use only the supplied facts.\n")


def observe(model, photos):
    answers = {field:model.generate([q]*len(photos), 22, photos) for field,q in QUESTIONS.items()}
    observations = []
    for i in range(len(photos)):
        raw = {k:vs[i].strip() for k,vs in answers.items()}
        descriptions = {k:extract(k,v) for k,v in raw.items()}
        observations.append((raw, descriptions))
    return observations


def generate(args):
    data = records(args.receipts, args.root)
    if args.limit is not None:
        data = data[:args.limit]
    model = LocalVLM(args.vlm)
    args.out.mkdir(parents=True,exist_ok=True)
    target = args.out / "observations.jsonl"
    with target.with_suffix(".partial").open("w") as f:
        for start in range(0,len(data),args.batch_size):
            batch = data[start:start+args.batch_size]
            photos = [photo(d["path"]) for d in batch]
            observed = observe(model, photos)
            texts = model.generate([NAIVE + json.dumps(compact(d["receipt"]),ensure_ascii=False) for d in batch], 200, photos)
            for d,(raw,obs),naive in zip(batch,observed,texts,strict=True):
                row = {k:v for k,v in d.items() if k != "path"}
                row.update(visual_raw=raw, visual=obs, naive=naive.strip())
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
            f.flush()
            print(f"{start+len(batch)}/{len(data)} described",flush=True)
    target.with_suffix(".partial").replace(target)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("--root",type=Path)
    p.add_argument("--vlm",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.batch_size < 1 or (a.limit is not None and a.limit < 1):
        p.error("Counts must be positive")
    generate(a)
