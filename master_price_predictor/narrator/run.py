"""Run one verified explanation or the complete paired experiment with checkpoint recovery."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from core import compact, require
from evaluation import finish
from generate_inputs import NAIVE, observe
from inputs import records
from narration import compose
from vision import QUESTIONS, approved, compatible, photo
from vlm import LocalVLM

REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"


def recover(path, manifest):
    recovered = []
    if not path.exists():
        return recovered
    with path.open("rb+") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(offset)
                break
            row = json.loads(line)
            i = len(recovered)
            require(i < len(manifest), "Checkpoint exceeds input length")
            source = manifest[i]
            require(all(row[k] == source[k] for k in ("id","receipt","photo_sha256","provenance")),
                    "Checkpoint and current input disagree")
            require(set(row["visual_raw"]) == set(QUESTIONS) and isinstance(row["naive"], str),
                    "Incomplete saved observation")
            recovered.append(row)
    return recovered


def run_benchmark(model, manifest, out, batch_size):
    final = out / "observations.jsonl"
    partial = final.with_suffix(".partial")
    rows = recover(final if final.exists() else partial, manifest)
    if final.exists():
        require(len(rows) == len(manifest), "Saved observations have a different size")
    else:
        print(f"Recovered {len(rows)}/{len(manifest)} validated observations", flush=True)
        with partial.open("a") as handle:
            for start in range(len(rows),len(manifest),batch_size):
                batch = manifest[start:start+batch_size]
                photos = [photo(row["path"]) for row in batch]
                observations = observe(model,photos)
                prompts = [NAIVE+json.dumps(compact(row["receipt"]),ensure_ascii=False) for row in batch]
                free = model.generate(prompts,200,photos)
                for item,(raw,_),note in zip(batch,observations,free,strict=True):
                    row = {k:v for k,v in item.items() if k!="path"}
                    row.update(visual_raw=raw, visual=approved(raw), naive=note.strip())
                    rows.append(row)
                    handle.write(json.dumps(row,ensure_ascii=False)+"\n")
                handle.flush()
                os.fsync(handle.fileno())
                print(f"Described {len(rows)}/{len(manifest)}",flush=True)
        partial.replace(final)
    return finish(model,rows,out,min(3,batch_size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts",type=Path)
    parser.add_argument("--root",type=Path,help="Base folder for relative photos")
    parser.add_argument("--vlm",type=Path,help="Local copy of the pinned SmolVLM checkpoint")
    parser.add_argument("--item",help="Print a single verified note and exit")
    parser.add_argument("--out",type=Path,default=Path("results/new-run"))
    parser.add_argument("--batch-size",type=int,default=6)
    parser.add_argument("--expect",type=int,help="Fail if the number of distinct garments differs")
    args = parser.parse_args()
    manifest = records(args.receipts,args.root)
    require(args.batch_size>=1,"Batch size must be positive")
    require(args.expect is None or len(manifest)==args.expect,"Unexpected garment count")
    if args.vlm is None:
        from huggingface_hub import snapshot_download
        args.vlm = Path(snapshot_download("HuggingFaceTB/SmolVLM-256M-Instruct",revision=REVISION))
    if args.item:
        selected = [r for r in manifest if r["id"]==args.item]
        require(len(selected)==1,"Unknown garment ID")
        row = selected[0]
        model=LocalVLM(args.vlm)
        raw,_ = observe(model,[photo(row["path"])])[0]
        row["visual"]=compatible(approved(raw),row["receipt"]["category"])
        print(next(compose(model,[row])))
        return
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(run_benchmark(LocalVLM(args.vlm),manifest,args.out,args.batch_size),indent=2))


if __name__=="__main__":
    main()
