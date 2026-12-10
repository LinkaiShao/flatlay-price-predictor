"""Cross-VLM consensus: keep a photo only if EVERY model says FRONT and the SAME garment type,
and that type is one of JACKET SHIRT PANTS SHORTS DRESS. One photo per SKU.

One exception (tier "2/3+category"): SHORTS where both Qwen models say SHORTS, InternVL says PANTS,
and Farfetch's own category is a shorts category. InternVL systematically calls knee-length shorts
"pants"; a visual check of those photos showed real shorts. Views must still be unanimous FRONT.
Every pick is then vetoed if Farfetch's department/category/title contradicts the type (suits and sets,
underwear and swim briefs, hoodies labelled jacket, shirt-dresses labelled shirt, ...). See ff_catmap.py.

usage: ff_agree.py DEST STAGE1 STAGE2 PRICES CRUMBS VOTES...   (each VOTES file = one model)
"""
import csv, json, os, sys, pathlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ff_brand import full_brand
from ff_catmap import veto, confirms, coarse
import itertools, shutil, statistics
from PIL import Image

DATA = pathlib.Path("/mnt/nvme0/fashion_encoder_data")
DEST, STAGE1, STAGE2, PRICES, CRUMBS, *VOTES = sys.argv[1:]
DEST = pathlib.Path(DEST)
KEEP = ["JACKET", "SHIRT", "PANTS", "SHORTS", "DRESS"]
# META=path.json -> {sku: {brand, title, product_url}} for sources without retailer/farfetch/sku records (Farfetch-SG)
META = json.load(open(os.environ["META"])) if os.environ.get("META") else None

NOT_GARMENT = {"Performance Trainers", "Ski Accessories", "Equipment", "Snow Boots", "Helmets", "Lingerie Accessories"}
CLOTHING = {"Clothing", "Girls Clothing", "Boys Clothing", "Baby Girl Clothing", "Baby Boy Clothing",
            "Lingerie & Nightwear", "Activewear", "Underwear & Socks"}
PREOWNED_CLOTHING = {"Pre-Owned Tops", "Pre-Owned Dresses", "Pre-Owned Pants", "Pre-Owned Jackets",
                     "Pre-Owned Skirts", "Pre-Owned Coats", "Pre-Owned Suits"}
def is_clothing(path):
    if not path: return False
    if len(path) > 1 and path[1] in NOT_GARMENT: return False
    if path[0] in CLOTHING: return True
    return path[0] == "Pre-Owned" and len(path) > 1 and path[1] in PREOWNED_CLOTHING

names = [pathlib.Path(v).stem for v in VOTES]
votes = []  # per model: image_id -> (view, type)
for v in VOTES:
    votes.append({(r := json.loads(l))["image_id"]: (r["view"], r["type"]) for l in open(v)})
s1 = {(r := json.loads(l))["image_id"]: r for l in open(STAGE1)}
s2 = {(r := json.loads(l))["image_id"]: r for l in open(STAGE2)}
prices = {r["sku"]: r for r in csv.DictReader(open(PRICES))}
crumbs = json.load(open(CRUMBS))

# ---- agreement statistics over photos every model labelled
common = set.intersection(*(set(v) for v in votes))
stats = dict(models=names, photos_labelled_by_all=len(common))
for (i, a), (j, b) in itertools.combinations(enumerate(names), 2):
    stats[f"view_agree {a}~{b}"] = round(sum(votes[i][k][0] == votes[j][k][0] for k in common) / len(common), 4)
    stats[f"type_agree {a}~{b}"] = round(sum(votes[i][k][1] == votes[j][k][1] for k in common) / len(common), 4)
stats["all_front"] = sum(all(v[k][0] == "FRONT" for v in votes) for k in common)
stats["all_front_same_type"] = sum(all(v[k][0] == "FRONT" for v in votes) and len({v[k][1] for v in votes}) == 1 for k in common)
for n, v in zip(names, votes):
    stats[f"views {n}"] = dict(collections.Counter(v[k][0] for k in common).most_common())
    stats[f"types {n}"] = dict(collections.Counter(v[k][1] for k in common).most_common())

# ---- consensus photos -> one per SKU
agreed = collections.defaultdict(list)
INTERNVL = next((i for i, n in enumerate(names) if "internvl" in n.lower()), None)
for k in common:
    vv = [v[k] for v in votes]
    if not all(x[0] == "FRONT" for x in vv): continue
    if len({x[1] for x in vv}) == 1 and vv[0][1] in KEEP:
        agreed[s1[k]["sku"]].append((k, vv[0][1], "3/3"))
    elif (INTERNVL is not None and vv[INTERNVL][1] == "PANTS"
          and all(x[1] == "SHORTS" for i, x in enumerate(vv) if i != INTERNVL)
          and confirms("SHORTS", crumbs.get(s1[k]["sku"], {}).get("path", []))):
        agreed[s1[k]["sku"]].append((k, "SHORTS", "2/3+category"))
rows, skipped = [], collections.Counter()
for sku, ph in agreed.items():
    c = crumbs.get(sku, {"path": [], "gender": ""})
    if not is_clothing(c["path"]): skipped["not_clothing_dept"] += 1; continue
    pr = prices.get(sku)
    if not pr or not pr["price_usd"]: skipped["no_price"] += 1; continue
    typ = collections.Counter(t for _, t, _ in ph).most_common(1)[0][0]
    rec = META[sku] if META is not None else json.loads((DATA / "retailer/farfetch/sku" / f"{sku}.json").read_text())
    why = veto(typ, c["path"], rec.get("title"))
    if why: skipped[f"veto {typ.lower()} {why}"] += 1; continue
    ph = [p for p in ph if p[1] == typ]
    ph.sort(key=lambda p: (p[2] != "3/3", -round(s2.get(p[0], {}).get("p", {}).get("FRONT", 0), 2), -s1[p[0]]["fg"]))
    best, _, tier = ph[0]
    # Farfetch "Swimming Trunks" mixes board shorts with brief / square-cut trunks that all 3 VLMs call SHORTS.
    # Brief cuts are wide and low: bbox h/w (normalised coords, 3:4 photos) <= 0.54 vs >= 0.57 for real swim shorts.
    if typ == "SHORTS" and any("trunks" in p.lower() for p in c["path"][1:]):
        x0, y0, x1, y1 = s1[best]["bbox"]
        if (y1 - y0) / (x1 - x0) < 0.55: skipped["veto shorts brief-cut trunks"] += 1; continue
    rows.append(dict(type=typ.lower(), sku=sku, image_id=best, price_usd=pr["price_usd"], original_usd=pr["original_usd"],
                     price_kind=pr["kind"], brand=rec["brand"] if META is not None else full_brand(rec), title=rec["title"], gender=c["gender"],
                     department=c["path"][0] if c["path"] else "", category=" > ".join(c["path"][1:]),
                     type_votes=tier, category_class=coarse(c["path"]) or "", n_agreeing_photos=len(ph),
                     p_front_qwen25=round(s2.get(best, {}).get("p", {}).get("FRONT", 0), 4),
                     source=s1[best]["local"], product_url=rec["product_url"]))
rows.sort(key=lambda r: (KEEP.index(r["type"].upper()), float(r["price_usd"])))

# ---- write: per-type symlink folders (price-sortable names), thumbnails, manifest, gallery
for t in KEEP + ["thumbs"]:
    if (DEST / t.lower()).exists(): shutil.rmtree(DEST / t.lower())   # only ever holds our own links/thumbs
    (DEST / t.lower()).mkdir(parents=True)
for r in rows:
    src = DATA / r["source"]; name = f"{round(float(r['price_usd'])):07d}_{r['sku']}"; ext = src.suffix
    os.symlink(os.path.relpath(src, DEST / r["type"]), DEST / r["type"] / f"{name}{ext}")
    r["image"] = f"{r['type']}/{name}{ext}"; r["thumb"] = f"thumbs/{r['sku']}.jpg"
    im = Image.open(src).convert("RGB"); im.thumbnail((300, 400)); im.save(DEST / r["thumb"], quality=82)
with open(DEST / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
by = collections.defaultdict(list)
for r in rows: by[r["type"]].append(r)
stats["selected_per_type"] = {t: len(v) for t, v in by.items()}
stats["median_price_per_type"] = {t: statistics.median(float(r["price_usd"]) for r in v) for t, v in by.items()}
stats["skipped"] = dict(sorted(skipped.items(), key=lambda kv: -kv[1]))
stats["shorts_by_tier"] = dict(collections.Counter(r["type_votes"] for r in by.get("shorts", [])))
json.dump(stats, open(DEST / "agreement_stats.json", "w"), indent=1)

data = {t: [[r["thumb"], float(r["price_usd"]), float(r["original_usd"]), r["brand"], r["title"], r["product_url"], r["image"], r["sku"]]
            for r in by[t]] for t in by}
page = """<!doctype html><html><head><meta charset="utf-8"><title>Farfetch fronts by price</title>
<style>
body{margin:0;font:13px/1.4 system-ui,sans-serif;background:#111;color:#ddd}
header{position:sticky;top:0;background:#181818;padding:10px 16px;border-bottom:1px solid #333;z-index:2}
h1{font-size:16px;margin:0 0 6px} .tabs button{background:#262626;color:#ddd;border:1px solid #444;padding:5px 12px;margin-right:6px;border-radius:5px;cursor:pointer}
.tabs button.on{background:#e8e8e8;color:#111} .ctl{margin-top:8px;color:#aaa} .ctl input{width:80px;background:#222;color:#ddd;border:1px solid #444;padding:3px}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;padding:16px}
.c{background:#fff;border-radius:6px;overflow:hidden;color:#111} .c img{width:100%;aspect-ratio:3/4;object-fit:contain;display:block}
.c div{padding:5px 7px 7px} .p{font-weight:700;font-size:14px} .o{color:#999;text-decoration:line-through;font-size:12px;margin-left:4px}
.b{color:#555;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis} a{color:inherit;text-decoration:none}
</style></head><body><header><h1>Farfetch front flat-lays &times; price &mdash; 3-VLM consensus</h1>
<div class="tabs" id="tabs"></div>
<div class="ctl">price $<input id="lo" type="number" placeholder="min"> to $<input id="hi" type="number" placeholder="max">
 &nbsp; sort <select id="so"><option value="a">low to high</option><option value="d">high to low</option></select>
 &nbsp; <span id="n"></span></div></header><div class="g" id="g"></div>
<script>
const D=__DATA__;let cur=Object.keys(D)[0];
const tabs=document.getElementById('tabs');
for(const t of Object.keys(D)){const b=document.createElement('button');b.textContent=t+' ('+D[t].length+')';b.onclick=()=>{cur=t;draw()};b.dataset.t=t;tabs.appendChild(b)}
function draw(){for(const b of tabs.children)b.className=b.dataset.t==cur?'on':'';
 const lo=+document.getElementById('lo').value||0,hi=+document.getElementById('hi').value||1e9;
 let L=D[cur].filter(r=>r[1]>=lo&&r[1]<=hi);if(document.getElementById('so').value=='d')L=L.slice().reverse();
 document.getElementById('n').textContent=L.length+' items';
 const f=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
 document.getElementById('g').innerHTML=L.map(r=>`<a class="c" href="${r[6]}" target="_blank" title="${f(r[4])} (${r[7]})"><img loading="lazy" src="${r[0]}"><div><span class="p">$${r[1].toLocaleString()}</span>${r[2]>r[1]?`<span class="o">$${r[2].toLocaleString()}</span>`:''}<div class="b">${f(r[3])}</div></div></a>`).join('')}
for(const id of ['lo','hi','so'])document.getElementById(id).oninput=draw;draw();
</script></body></html>"""
(DEST / "gallery.html").write_text(page.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
print(json.dumps({k: stats[k] for k in stats if not k.startswith(("views", "types"))}, indent=1))
