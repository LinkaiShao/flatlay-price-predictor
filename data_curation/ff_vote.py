"""One VLM's vote on every whole-item Farfetch clothing photo: VIEW and garment TYPE, from the image alone.

usage: ff_vote.py MODEL_ID STAGE1_JSONL OUT_JSONL [LIMIT]
No product title is shown: the label must come from the pixels, so that agreement between models
is not just agreement with Farfetch's (sometimes wrong) metadata.
"""
import json, os, re, sys, time, pathlib
import torch
from PIL import Image

DATA = pathlib.Path("/mnt/nvme0/fashion_encoder_data")
MODEL, STAGE1, OUT = sys.argv[1:4]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else 0
BS = int(os.environ.get("BS", "32"))
DEV = os.environ.get("DEVICE", "cuda")
SIDE = 448
VIEWS = ["FRONT", "BACK", "SIDE", "DETAIL", "WORN", "OTHER"]
TYPES = ["JACKET", "COAT", "SHIRT", "TSHIRT", "KNIT", "TOP", "PANTS", "SHORTS", "SKIRT", "DRESS", "JUMPSUIT", "OTHER"]

PROMPT = """Look at this fashion product photo and answer two questions.

VIEW - pick one:
FRONT = the whole garment alone (no person), laid flat, its front side facing the camera.
BACK = the whole garment alone, laid flat, its back side facing the camera.
SIDE = the whole garment alone but folded, turned sideways, or neither front nor back.
DETAIL = a close-up, or only part of the garment is visible.
WORN = a real person or any body part is visible.
OTHER = on a hanger or mannequin, or anything else.

TYPE of the main garment - pick one:
JACKET = jacket or blazer that opens down the front, about hip length (blazer, bomber, denim, leather, puffer, track, overshirt jacket).
COAT = outerwear reaching mid-thigh or longer (overcoat, trench, parka, long puffer).
SHIRT = shirt or blouse with a collar and buttons all the way down the front (long or short sleeve).
TSHIRT = t-shirt, polo shirt, tank top or vest top.
KNIT = sweater, jumper, cardigan, hoodie or sweatshirt.
TOP = any other top (camisole, crop top, bodysuit, corset).
PANTS = trousers, jeans, joggers, sweatpants, leggings.
SHORTS = shorts, bermudas, swim shorts.
SKIRT = skirt.
DRESS = dress.
JUMPSUIT = jumpsuit, playsuit, dungarees.
OTHER = underwear, lingerie, swimwear, socks, accessories, or a set of several garments.

Reply with exactly two words, VIEW then TYPE, for example: FRONT JACKET"""

def parse(text):
    toks = [re.sub(r"[^A-Z]", "", t) for t in re.split(r"[\s,;:/|]+", text.upper())]
    toks = [t for t in toks if t]
    vi = next((i for i, t in enumerate(toks) if t in VIEWS), None)
    if vi is None: return "UNPARSED", "UNPARSED"
    ty = next((t for t in toks[vi + 1:] if t in TYPES), "UNPARSED")
    return toks[vi], ty

def square(path):
    im = Image.open(DATA / path).convert("RGB"); im.thumbnail((SIDE, SIDE), Image.BICUBIC)
    c = Image.new("RGB", (SIDE, SIDE), (255, 255, 255)); c.paste(im, ((SIDE - im.width) // 2, (SIDE - im.height) // 2))
    return c

class DS(torch.utils.data.Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): r = self.rows[i]; return r, square(r["local"])

def rows_todo():
    rows = []
    for l in open(STAGE1):
        r = json.loads(l)
        if "touch" in r and max(r["touch"]) < 0.02:
            rows.append(dict(sku=r["sku"], image_id=r["image_id"], local=r["local"]))
    if LIMIT: rows = rows[:LIMIT]
    done = {json.loads(l)["image_id"] for l in open(OUT)} if os.path.exists(OUT) else set()
    return [r for r in rows if r["image_id"] not in done]

if __name__ == "__main__":
    from transformers import AutoProcessor, AutoModelForImageTextToText
    rows = rows_todo(); print(len(rows), "photos to label with", MODEL, flush=True)
    kw = {}
    if "InternVL" in MODEL: kw = dict(crop_to_patches=False)  # one 448 tile, no dynamic tiling
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=DEV).eval()
    dl = torch.utils.data.DataLoader(DS(rows), batch_size=BS, num_workers=0 if DEV == "cpu" else 8, collate_fn=lambda b: b)
    t0 = time.time(); k = 0
    with open(OUT, "a") as f:
        for batch in dl:
            conv = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}] for _, im in batch]
            inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", padding=True, **kw).to(DEV)
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=12, do_sample=False)
            ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for (r, _), a in zip(batch, ans):
                v, t = parse(a)
                f.write(json.dumps(dict(sku=r["sku"], image_id=r["image_id"], view=v, type=t, raw=a.strip()[:60])) + "\n")
            f.flush(); k += len(batch)
            if k % (BS * 25) < BS: print(f"{k}/{len(rows)} {k / (time.time() - t0):.1f} img/s", flush=True)
    print("done", round(time.time() - t0), "s", flush=True)
