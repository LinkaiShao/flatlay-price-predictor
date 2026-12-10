"""Verify and export saved notes against an original team receipt bundle, without loading VLM weights."""
import argparse
import csv
import json
from pathlib import Path

from core import require, usd
from evaluation import audit, changed, readlines
from inputs import records
from narration import verify
from vision import approved, compatible


def replay(source, results):
    rows=readlines(results/"notes.jsonl")
    manifest=records(source)
    require(len(rows)==len(manifest),"Item count mismatch")
    with (results/"comparison.csv").open("w",newline="") as handle:
        csvout=csv.writer(handle)
        csvout.writerow(["id","category","estimate_usd","reference_usd","verified_note","one_step_note",
                         "verified_valid","one_step_unlisted_dollar","one_step_missing_prediction","with_visual"])
        for row,item in zip(rows,manifest,strict=True):
            r=item["receipt"]
            require(row["id"]==item["id"] and row["photo_sha256"]==item["photo_sha256"] and row["receipt"]==r,
                    "Receipt identity mismatch")
            visual=compatible(approved(row["visual_raw"]),r["category"])
            require(row["visual"]==visual and verify(row["verified"],visual,r),"Saved explanation failed verification")
            if r["base"]!=r["pred"]:
                cf=changed(r)
                require(cf==row["counterfactual"]["receipt"] and verify(row["counterfactual"]["verified"],visual,cf)
                        and not verify(row["verified"],visual,cf),"Counterfactual failed verification")
            flags=audit(row["naive"],r)
            require(flags==row["naive_screen"],"Naive screen mismatch")
            csvout.writerow([row["id"],r["category"],usd(r["pred"]),usd(r["base"]),row["verified"],row["naive"],True,
                             flags["unlisted_dollar"],flags["missing_prediction"],any(visual.values())])
    print(f"Verified and exported {len(rows)} rows.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    replay(args.source,args.results)
