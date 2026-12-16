# What can the VLM see in a garment photo?

Jintong (Doris) Hou · DAF CV final project

Start from the repository root with Python 3.11 on Linux or macOS. Both examples run on CPU without the price predictor or the training set.

## Inspect one photo

<table><tr><td><img src="../../docs/images/thom-browne-trousers.jpg" width="150" alt="Flat-lay trousers used in the image-only demo"></td><td>On this photo the visual reader reported <strong>long sleeves</strong>. Supplying the category <code>pants</code> after inference removes that claim. The remaining observations can still be wrong.</td></tr></table>

```bash
python -m pip install -r visual_ranking/requirements.txt
python master_price_predictor/narrator/describe.py docs/images/thom-browne-trousers.jpg --category pants
```

The first run downloads [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) at the [pinned revision](NOTICE.md). Pass `--vlm /path/to/snapshot` to use local weights. You can substitute a photo of your own or omit the category to see only the image pass.

1. [The reader](generate_inputs.py) sees pixels and four fixed questions about cut, tailoring, hardware and surface appearance. It receives no price, filename, category or brand metadata. Visible labels can still reveal a brand.
2. [The visual filters](vision.py) extract a limited set of details. The JSON shows raw answers and accepted observations. A null field means the reader abstained. With a category, a third block shows what survived the compatibility check.
3. When the [team predictor](../narrate.py) supplies a receipt, [the narrator](narration.py) uses the accepted observations and selects from sentences that match the receipt. The price contributions come from the predictor. The reader cannot assign a dollar value to a button or certify a fiber from the photo.

## Test the filters and verifier offline

Use synthetic inputs to test the image-only prompts, the category filter and the receipt checks. These tests require only Pillow and the Python standard library.

```bash
python -m pip install pillow==12.3.0
python -m unittest discover -s master_price_predictor/narrator
```

## Check the original 50-case experiment

If you have the original local `notes.jsonl` from the team run, recheck it without photos or model weights. The records are excluded from this repository. The script recomputes the filters, changes each receipt and tries deliberately corrupted notes. It checks the counts below against the original run.

```bash
python master_price_predictor/narrator/check_saved.py /path/to/notes.jsonl
```

The experiment covered ten garments per category, with 25 photo-only and 25 supplied-brand predictions overall.

| Check | Result |
|---|---:|
| Notes retaining at least one visual detail | 42/50 |
| Items with a category conflict suppressed | 17/50 |
| Verified notes matching the original receipt | 50/50 |
| Verified notes matching a changed receipt across the category median | 50/50 |
| Intentionally corrupted notes rejected | 485/485 |
| Free-form notes with an unlisted amount | 14/50 |
| Free-form notes missing the estimate | 18/50 |

The retained details covered cut in 31 cases, hardware in 20, surface in 5 and tailoring in 1. Counts overlap. We added the compatibility check after observing errors on pants and shorts. No independent visual annotations were available. The price model had seen these photos during training, so this replay measures agreement with supplied receipts. See [the evaluation notes](RESULTS_original.md) for limitations.

## Generate explanations from team receipts

For a fresh run, use the team's exported folder containing `receipts.jsonl` and matching `images/`. When a receipt includes a logo edit, the reader sees the grayed image.

```bash
N=master_price_predictor/narrator
DATA=/path/to/math_receipts_v1
python "$N/run.py" "$DATA" --item r01
python "$N/run.py" "$DATA" --expect 50 --out /tmp/narrator-run
python "$N/replay.py" "$DATA" /tmp/narrator-run
```

Use a fresh output folder when changing models or prompts. The paired run compares verified and free-form explanations on the same views. Replay checks the original inputs and exports `comparison.csv`. For the separate image-only ranking experiment, see [DINOv2 and jacket crops](../../visual_ranking/).
