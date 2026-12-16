"""Recheck the 50 saved narrator outputs. Only Pillow and the standard library are needed."""
import argparse
from collections import Counter
from pathlib import Path

from core import TEAM, require, validate
from evaluation import audit, changed, mutations, readlines
from narration import verify
from vision import approved, compatible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes", type=Path, help="Original notes.jsonl from the 50-case team run")
    records = readlines(parser.parse_args().notes)
    require(len(records) == len({row["id"] for row in records}) == 50, "Expected 50 distinct IDs")
    missing = unlisted = retained = filtered = flips = 0
    checks = Counter()
    regimes = Counter()
    slots = Counter()
    for row in records:
        item = row["id"]
        receipt = validate(row["receipt"])
        require(receipt["source"] == TEAM, f"{item}: wrong source")
        regimes[receipt["brand"]] += 1
        blind = approved(row["visual_raw"])
        require(row["visual"] == compatible(blind, receipt["category"]), f"{item}: visual mismatch")
        filtered += blind != row["visual"]
        retained += any(row["visual"].values())
        slots.update(name for name, value in row["visual"].items() if value)

        note = row["verified"]
        require(verify(note, row["visual"], receipt), f"{item}: original failed")
        flags = audit(row["naive"], receipt)
        unlisted += flags["unlisted_dollar"]
        missing += flags["missing_prediction"]

        edits = mutations(note, row)
        require(all(edits.values()), f"{item}: an altered note passed")
        checks.update(edits.keys())

        other = changed(receipt)
        require((receipt["pred"] - receipt["base"]) * (other["pred"] - other["base"]) < 0,
                f"{item}: receipt did not cross the median")
        require(not verify(note, row["visual"], other), f"{item}: stale note accepted")
        cf = row["counterfactual"]
        require(cf["receipt"] == other, f"{item}: changed receipt mismatch")
        require(verify(cf["verified"], row["visual"], other), f"{item}: changed note failed")
        flips += 1

    require(regimes == {"given": 25, "inferred": 25}, "Unexpected input mix")
    require((unlisted, missing, retained, filtered) == (14, 18, 42, 17), "Benchmark counts changed")
    require(slots == {"cut": 31, "tailoring": 1, "hardware": 20, "surface": 5}, "Visual counts changed")
    require(sum(checks.values()) == 485, "Unexpected number of test edits")
    print(f"Original notes verified: {len(records)}/50")
    print(f"Free text: {unlisted} with an unlisted amount, {missing} missing the price")
    print(f"Changed notes verified after crossing the category median: {flips}/50")
    print(f"Corrupted notes rejected: {sum(checks.values())}/485")
    print("Retained details:", dict(slots))
    print(f"Category conflicts suppressed: {filtered}. Notes retaining a visual detail: {retained}.")


if __name__ == "__main__":
    main()
