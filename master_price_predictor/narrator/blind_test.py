"""Prepare short anonymous reading forms and score returned forms."""
import argparse
import csv
from pathlib import Path
from random import Random
from evaluation import MONEY, readlines
from narration import clauses
from core import ranked, require


def prepare(notes, out):
    rows=readlines(notes)
    rng=Random(549)
    sample=[]
    for high in [False, True]:
        eligible=[x for x in rows if x["id"]!="r01" and
                  x["receipt"]["pred"]!=x["receipt"]["base"] and
                  (x["receipt"]["pred"]>x["receipt"]["base"])==high]
        sample.extend(rng.sample(eligible,min(4,len(eligible))))
    rng.shuffle(sample)
    out.mkdir(exist_ok=True,parents=True)
    with (out/"reader.csv").open("w",newline="") as form, (out/"facilitator_key.csv").open("w",newline="") as gold:
        writer,key=csv.writer(form),csv.writer(gold)
        writer.writerow(["question","note_excerpt","answer"])
        key.writerow(["question","id","correct"])
        for i,row in enumerate(sample,1):
            r=row["receipt"]
            bank=clauses(r,row["visual"])
            keep={s for k in ["visual"]+ranked(r) for s in bank[k]}
            words=" ".join(MONEY.sub("[amount]",s) for s in row["verified"].splitlines() if s in keep)
            writer.writerow([i,words,""])
            key.writerow([i,row["id"],"high" if r["pred"]>r["base"] else "low"])


def score(key_file, paths):
    with key_file.open() as f:
        key={r["question"]:r["correct"] for r in csv.DictReader(f)}
    print("reader,correct,assigned,unclear,blank")
    for i,path in enumerate(paths,1):
        with path.open() as f:
            rows=list(csv.DictReader(f))
        require(len(rows)==len(key) and {r["question"] for r in rows}==key.keys(),"Form mismatch")
        answers={r["question"]:r["answer"].strip().lower() for r in rows}
        require(all(a in {"high","low","unclear",""} for a in answers.values()),"Unknown response")
        print(i,sum(a==key[k] for k,a in answers.items()),len(key),sum(a=="unclear" for a in answers.values()),
              sum(a=="" for a in answers.values()),sep=",")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="action",required=True)
    prep=subs.add_parser("prepare")
    prep.add_argument("notes",type=Path)
    prep.add_argument("out",type=Path)
    scoring=subs.add_parser("score")
    scoring.add_argument("key",type=Path)
    scoring.add_argument("forms",type=Path,nargs="+")
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.notes,a.out)
    else:
        score(a.key,a.forms)
