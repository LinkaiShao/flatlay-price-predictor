"""Gray out OBVIOUS logos on the consensus front flats with SAM3 text prompts -> logo-agnostic images.

usage: ff_logo.py detect CONSENSUS_DIR [LIMIT]   SAM3 pass (GPU, ~25 min). Saves every instance, never decides.
       ff_logo.py render CONSENSUS_DIR [LIMIT]   applies the rule below and writes images (CPU, minutes).
OUTDIR env overrides the output folder (default CONSENSUS_DIR/nologo).

detect -> nologo/_detections/{sku}.npz   every SAM3 instance (prompt, score, box, bit-packed mask at half res)
render -> nologo/{type}/{price}_{sku}.webp   grayed image, or a symlink to the original when nothing was grayed
          nologo/_heavy_logo/{type}/...      grayed images whose logo IS the design (see HEAVY)
          nologo/masks/{sku}.png             the gray-out mask actually applied (full res, after dilation)
          nologo/thumbs/{sku}.jpg            300x400 thumbnail of the grayed image
          nologo/logos.jsonl                 per SKU: every instance with its decision

Rule: only things that are OBVIOUSLY a logo. A design detail that happens to carry the brand
(a pocket cut, hardware, a tonal pattern) is left alone.
  prompts   logo, lettering, brand label, patch      negative prompt: button
  gray an instance if   logo or lettering >= 0.5
                   or   brand label >= 0.4             (sewn-in labels with the brand name)
                   or   patch >= 0.5 AND a logo / lettering / brand label instance >= 0.3 sits on it (logo badges)
  never gray            anything > 4% of the image, or anything mostly inside a button (buttons are structure)
  kept masks are unioned, dilated by 6 px (at 1920 px width) and filled flat gray (128,128,128).
  HEAVY: >= 12 grayed instances, >= 2% of the image grayed, or a logo/lettering >= 0.5 too large to gray
  -> nologo/_heavy_logo/ (all-over logo prints, logo patchwork, giant wordmarks), since graying them
  removes the garment's design. heavy_reason in logos.jsonl says which.
"""
import csv, json, os, sys, time, pathlib, concurrent.futures as cf
import numpy as np, cv2
from PIL import Image

MODE, DEST = sys.argv[1], pathlib.Path(sys.argv[2]); LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0
OUT = pathlib.Path(os.environ.get("OUTDIR") or DEST / "nologo")
DET = OUT / "_detections"
SAM, REV = "facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7"
POS, NEG = ["logo", "lettering", "brand label", "patch"], ["button"]
T_DETECT, T_BUTTON = 0.25, 0.5
T_LOGO, T_LABEL, T_PATCH, T_PATCH_CO = 0.5, 0.4, 0.5, 0.3
MAX_FRAC, OVERLAP, IN_BUTTON = 0.04, 0.3, 0.5
HEAVY_N, HEAVY_PCT = 12, 2.0
TYPES = ["jacket", "shirt", "pants", "shorts", "dress"]
GRAY, DIL_FRAC, WORK_SCALE = 128, 6 / 1920, 0.5


def rows_of():
    rows = list(csv.DictReader(open(DEST / "manifest.csv")))
    return rows[:: max(1, len(rows) // LIMIT)][:LIMIT] if LIMIT else rows


# ---------------------------------------------------------------- detection storage
def pack(masks, meta, hw, path):
    bits, off = [], 0
    for m, d in zip(masks, meta):
        ys, xs = np.nonzero(m)
        if len(xs) == 0: d.update(box=[0, 0, 0, 0], off=off, nbytes=0); continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        b = np.packbits(m[y0:y1, x0:x1].ravel()); bits.append(b)
        d.update(box=[x0, y0, x1, y1], off=off, nbytes=len(b)); off += len(b)
    np.savez_compressed(path, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8),
                        bits=np.concatenate(bits) if bits else np.zeros(0, np.uint8), hw=np.array(hw))


def unpack(path):
    z = np.load(path); meta = json.loads(z["meta"].tobytes()); bits = z["bits"]; h, w = z["hw"]
    out = []
    for d in meta:
        m = np.zeros((h, w), bool); x0, y0, x1, y1 = d["box"]
        if d["nbytes"]:
            m[y0:y1, x0:x1] = np.unpackbits(bits[d["off"]:d["off"] + d["nbytes"]])[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0).astype(bool)
        out.append((d["prompt"], d["score"], m))
    return out, (h, w)


# ---------------------------------------------------------------- rule
def select(inst, buttons):
    """inst: [(prompt, score, mask)] at work res. Returns kept indices and a decision per instance."""
    B = np.logical_or.reduce([m for _, _, m in buttons]) if buttons else None
    area = [m.sum() for _, _, m in inst]; npx = inst[0][2].size if inst else 1
    keep, why = [], []
    for i, (p, s, m) in enumerate(inst):
        a = area[i]
        if a == 0: why.append("empty"); continue
        if a / npx > MAX_FRAC: why.append("too_large"); continue
        if B is not None and (m & B).sum() >= IN_BUTTON * a: why.append("button"); continue
        if p in ("logo", "lettering") and s >= T_LOGO: keep.append(i); why.append("logo"); continue
        if p == "brand label" and s >= T_LABEL: keep.append(i); why.append("label"); continue
        if p == "patch" and s >= T_PATCH and any(
                q != "patch" and t >= T_PATCH_CO and (m & n).sum() >= OVERLAP * min(a, area[j])
                for j, (q, t, n) in enumerate(inst)):
            keep.append(i); why.append("logo_patch"); continue
        why.append("not_obvious")
    return keep, why


# ---------------------------------------------------------------- detect
def detect():
    import torch
    from transformers import Sam3Model, Sam3Processor
    DET.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows_of() if not (DET / f"{r['sku']}.npz").exists()]
    print(len(rows), "images to detect", flush=True)

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i], np.asarray(Image.open(DEST / rows[i]["image"]).convert("RGB"))

    proc = Sam3Processor.from_pretrained(SAM, revision=REV, local_files_only=True)
    net = Sam3Model.from_pretrained(SAM, revision=REV, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    torch.backends.cuda.enable_cudnn_sdp(False)
    with torch.inference_mode():
        texts = []
        for q in POS + NEG:
            t = proc(text=q, return_tensors="pt").to("cuda")
            texts.append((q, net.get_text_features(**t).pooler_output, t["attention_mask"]))
    dl = torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=6, prefetch_factor=4)
    pool = cf.ThreadPoolExecutor(4); futs = []; t0 = time.time()
    for n, (r, arr) in enumerate(dl, 1):
        arr = arr.numpy() if torch.is_tensor(arr) else arr
        H, W = arr.shape[:2]; h, w = round(H * WORK_SCALE), round(W * WORK_SCALE)
        pix = proc(images=Image.fromarray(arr), return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
        masks, meta = [], []
        with torch.inference_mode():
            vis = net.get_vision_features(pixel_values=pix)
            for q, te, am in texts:
                o = net(vision_embeds=vis, text_embeds=te, attention_mask=am)
                g = proc.post_process_instance_segmentation(o, threshold=T_BUTTON if q in NEG else T_DETECT,
                                                            mask_threshold=0.5, target_sizes=[(h, w)])[0]
                for m, s in zip(g["masks"], g["scores"]):
                    masks.append(m.bool().cpu().numpy()); meta.append(dict(prompt=q, score=round(float(s), 4)))
        futs.append(pool.submit(pack, masks, meta, (h, w), DET / f"{r['sku']}.npz"))
        if len(futs) > 64: [f.result() for f in futs[:32]]; futs = futs[32:]
        if n % 500 == 0: print(f"{n}/{len(rows)} {n / (time.time() - t0):.2f} img/s", flush=True)
    [f.result() for f in futs]
    print("detect done", round(time.time() - t0), "s", flush=True)


# ---------------------------------------------------------------- render
def render_one(r):
    allinst, _ = unpack(DET / f"{r['sku']}.npz")
    inst = [x for x in allinst if x[0] in POS]; buttons = [x for x in allinst if x[0] in NEG]
    keep, why = select(inst, buttons)
    rec = dict(sku=r["sku"], type=r["type"], n_buttons=len(buttons), n_logos=len(keep),
               instances=[dict(prompt=p, score=s, area_pct=round(float(m.mean()) * 100, 4), decision=why[i])
                          for i, (p, s, m) in enumerate(inst)])
    rel = f"{r['type']}/{pathlib.Path(r['image']).name}"
    for old in (OUT / rel, OUT / "_heavy_logo" / rel, OUT / "masks" / f"{r['sku']}.png", OUT / "thumbs" / f"{r['sku']}.jpg"):
        if old.is_symlink() or old.exists(): old.unlink()
    # a confident logo too big to gray (> MAX_FRAC) means the logo IS the design -> heavy, never "logo-free"
    big = any(why[i] == "too_large" and p in ("logo", "lettering") and s >= T_LOGO for i, (p, s, _) in enumerate(inst))
    if not keep:
        if big: rel = "_heavy_logo/" + rel
        dst = OUT / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(os.path.realpath(DEST / r["image"]), dst.parent), dst)
        rec.update(gray_pct=0.0, heavy=big, heavy_reason="large_logo" if big else "", image=f"nologo/{rel}")
        return rec
    arr = np.asarray(Image.open(DEST / r["image"]).convert("RGB")).copy(); H, W = arr.shape[:2]
    U = cv2.resize(np.logical_or.reduce([inst[i][2] for i in keep]).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    k = max(1, round(DIL_FRAC * W))
    mask = cv2.dilate(U, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    frac = float(mask.mean())
    reason = "large_logo" if big else "many_logos" if len(keep) >= HEAVY_N else "gray_area" if frac * 100 >= HEAVY_PCT else ""
    if reason: rel = "_heavy_logo/" + rel
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
    arr[mask] = GRAY; im = Image.fromarray(arr)
    im.save(OUT / rel, quality=92, method=4)
    Image.fromarray(mask.astype(np.uint8) * 255).convert("1").save(OUT / "masks" / f"{r['sku']}.png", optimize=True)
    im.thumbnail((300, 400)); im.save(OUT / "thumbs" / f"{r['sku']}.jpg", quality=82)
    rec.update(gray_pct=round(frac * 100, 4), heavy=bool(reason), heavy_reason=reason, image=f"nologo/{rel}")
    return rec


def render():
    rows = rows_of()
    for d in ["masks", "thumbs"] + sorted({r["type"] for r in rows}): (OUT / d).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(12) as ex, open(OUT / "logos.jsonl.tmp", "w") as f:
        for i, rec in enumerate(ex.map(render_one, rows, chunksize=16), 1):
            f.write(json.dumps(rec) + "\n")
            if i % 2000 == 0: print(f"render {i}/{len(rows)}", flush=True)
    os.replace(OUT / "logos.jsonl.tmp", OUT / "logos.jsonl")
    R = [json.loads(l) for l in open(OUT / "logos.jsonl")]
    # drop outputs of SKUs no longer in the manifest (these folders only ever hold our own files)
    live = {OUT / r["image"].removeprefix("nologo/") for r in R}; skus = {r["sku"] for r in R}; n_stale = 0
    for d in [OUT / t for t in TYPES] + [OUT / "_heavy_logo" / t for t in TYPES]:
        for p in (d.iterdir() if d.is_dir() else []):
            if p not in live: p.unlink(); n_stale += 1
    for d in ("masks", "thumbs"):
        for p in (OUT / d).iterdir():
            if p.stem not in skus: p.unlink(); n_stale += 1
    if n_stale: print("removed", n_stale, "stale files of SKUs no longer in the manifest", flush=True)
    print("render done", round(time.time() - t0), "s;", len(R), "SKUs;", sum(r["n_logos"] > 0 for r in R), "grayed;",
          sum(r["heavy"] for r in R), "heavy", flush=True)


if __name__ == "__main__":
    {"detect": detect, "render": render}[MODE]()
