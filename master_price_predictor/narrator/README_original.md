---
language:
- en
tags:
- garment-pricing
- explainability
- computer-vision
- evaluation
---

# Garment price narrator

Jintong (Doris) Hou · DAF CV final project

This runner turns one garment photo and a pricing receipt into a checked explanation. It tells the reader how the predicted list price compares with the training median for that garment type, which factors moved it up or down, and how the estimate changed when the logo was grayed. Linkai’s [flat-lay price predictor](https://huggingface.co/linsha1/flatlay-price-predictor) supplies the receipt. The narrator uses [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct).

## Run the jacket demo

Use Python 3.11 on macOS or Linux. A CPU is sufficient. Unzip the team’s **math_receipts_v1.zip**. The input folder must contain **receipts.jsonl** and the matching **images/** directory. The commands below assume the export is under Downloads.

```bash
git clone https://huggingface.co/Jintong11221177/garment-price-narrator
cd garment-price-narrator
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py ~/Downloads/math_receipts_v1 --item r01
```

The last command prints a single explanation. For jacket **r01**, the expected estimate is **$373.67**, its 80% interval is **$301.40–$450.10**, and graying the logo raises the estimate to **$400.71**. The VLM checkpoint downloads on the first run. To use a local copy, add `--vlm /path/to/snapshot`. The pricing model’s weights are unnecessary for replaying its exported receipts.

## Reproduce the comparison

From the cloned folder with the environment active, run:

```bash
python run.py ~/Downloads/math_receipts_v1 --expect 50 --out results/reproduction
python replay.py ~/Downloads/math_receipts_v1 results/reproduction
```

Open **results/reproduction/comparison.csv** for side-by-side explanations. **metrics.json** contains the counts, and **notes.jsonl** records both notes, visual observations, and the changed-receipt tests. Rerunning the benchmark in the same output folder resumes from saved observations after checking the inputs. Use a fresh output folder when changing the model or prompts.

## How the code fits together

| Stage | Files | Responsibility |
|---|---|---|
| Input | `inputs.py`, `core.py` | Read the exported receipt, check the dollar arithmetic in integer cents, and locate the matching photo. |
| Blind visual description | `vision.py`, `vlm.py`, `generate_inputs.py` | Ask four image-only questions about cut, tailoring, hardware, and surface appearance. The same VLM also generates the one-step comparison note when given the image and pricing facts together. |
| Compose and verify | `narration.py` | Select phrasing from receipt-grounded sentences. Check the final text against the allowed observations, point estimate, interval, signed factors in order, brand status, and logo effect. |
| Evaluation | `run.py`, `evaluation.py`, `replay.py` | Run both methods, change receipts to test whether explanations flip, inject incorrect claims, and export the comparison. |
| Human reading pilot | `blind_test.py` | Prepare a form with prices and the high/low verdict hidden, then score completed responses. |

## Results on the 50 team receipts

All 50 three-step explanations matched the supplied receipt. The one-step VLM included a dollar amount absent from the receipt in **14/50** notes and omitted the predicted price in **18/50**. All 50 verified notes switched direction when the receipt moved the estimate across the category median.

The visual reader proposed sleeves on 17 pairs of pants or shorts. A category check added after inspecting this sample suppressed those claims. The final notes retained at least one appearance detail for 42/50 items. These figures describe narration on photos the pricing model had seen during training. Visual correctness and human comprehension still need independent evaluation.

[Full results](https://huggingface.co/Jintong11221177/garment-price-narrator/blob/main/RESULTS.md) · [Benchmark counts](https://huggingface.co/Jintong11221177/garment-price-narrator/blob/main/results/team-final/metrics.json)

## Run the blind reading pilot

```bash
python blind_test.py prepare results/reproduction/notes.jsonl blind-study
python blind_test.py score blind-study/facilitator_key.csv completed-reader-01.csv
```

Give each reader only **blind-study/reader.csv**. Ask them to mark each estimate **high**, **low**, or **unclear** relative to the category median. Save their returned copy as **completed-reader-01.csv** for the scoring command.
