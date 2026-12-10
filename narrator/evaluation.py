"""Independent text screens, changed-input tests, and per-item audit output."""
import copy
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from core import (BRANDS, NO_MASK, TEAM, cents, label, ranked, require, usd, validate)
from narration import clauses, compose, rel, verify
from vision import approved, compatible

MONEY = re.compile(r"(?:\$|\bUSD\s*)\s*([\d,]+(?:\.\d+)?)|\b([\d,]+(?:\.\d+)?)\s*(?:dollars|USD)\b",re.I)
FIBER = re.compile(r"\b(?:cashmere|mulberry silk|silk|cotton|linen|wool|polyester|nylon|viscose|acrylic|mohair|alpaca)\b",re.I)


def audit(note,r):
    amounts = []
    for ma in MONEY.finditer(note):
        token = (ma[1] or ma[2]).replace(",","").rstrip(".")
        if token:
            amounts.append(Decimal(token)*100)
    allowed = {r["base"],r["pred"],*(r["interval"] or []),*(abs(x) for x in r["lines"].values())}
    if r["mask_change"] is not None:
        allowed.update([r["original"],r["grayed"],abs(r["mask_change"])])
    return dict(unlisted_dollar=any(n not in allowed for n in amounts),
                missing_prediction=r["pred"] not in amounts,
                missing_reference=r["base"] not in amounts,
                missing_any_nonzero_factor_amount=any(abs(n) not in amounts for n in r["lines"].values() if n),
                fiber_mention_for_review=bool(FIBER.search(note)))


def changed(r):
    """Make a feasible counterfactual by negating the contributions and scaling down if needed."""
    c=copy.deepcopy(r)
    total=r["pred"]-r["base"]
    require(total != 0,"Price/reference tie has no high/low reversal")
    coeff=min(Decimal(1),Decimal(r["base"])/max(1,2*abs(total)))
    c["lines"]={k:int(round(-n*coeff)) for k,n in r["lines"].items()}
    goal=-int(round(total*coeff)) or (-1 if total>0 else 1)
    biggest=ranked(r)[0]
    c["lines"][biggest]+=goal-sum(c["lines"].values())
    c["pred"]=r["base"]+goal
    if r["interval"] is not None:
        c["interval"]=[max(1,round(n*c["pred"]/r["pred"])) for n in r["interval"]]
    if r["mask_change"] is not None:
        delta = -min(abs(r["mask_change"]),max(1,c["pred"]//2))*(1 if r["mask_change"]>0 else -1)
        c["mask_change"]=delta
        c["original"]=c["pred"] if c["source"]==TEAM else c["pred"]-delta
        c["grayed"]=c["original"]+delta
    return validate(c)


def mutations(note,row):
    r,v=row["receipt"],row["visual"]
    bank=clauses(r,v)
    def locate(key):
        return next(l for l in note.splitlines() if l in bank[key])
    a,b=ranked(r)[:2]
    first=locate(a)
    reversed_first=first.replace("added","removed").replace("+$","-$") if r["lines"][a]>0 else first.replace("removed","added").replace("-$","+$")
    altered={"one_cent":note.replace(locate("price"),locate("price").replace(usd(r["pred"]),usd(r["pred"]+1),1)),
             "sign":note.replace(first,reversed_first),
             "order":note.replace(first+"\n"+locate(b),locate(b)+"\n"+first),
             "brand_status":note.replace(locate("brand"), next(v for v in BRANDS.values() if v!=locate("brand"))),
             "cashmere":note+"\nThis garment is 100% cashmere.",
             "silk":note+"\nThis piece is made of pure mulberry silk.",
             "visual_dollars":note+"\nThe visible stitching added "+usd(abs(r["lines"][a]))+".",
             "mask_status_or_direction":note.replace(locate("mask"), NO_MASK if r["mask_change"] is not None else "Graying the logo lowered the estimate by $1.00.")}
    if r["interval"]:
        lo=r["interval"][0]
        altered["range"]=note.replace(locate("range"),locate("range").replace(usd(lo),usd(lo+1),1))
    if r["mask_change"]:
        line=locate("mask")
        opposites={"raised":"lowered","lowered":"raised","a rise":"a drop","a drop":"a rise"}
        old=next(word for word in opposites if word in line)
        altered["mask_sign"]=note.replace(line,line.replace(old,opposites[old]))
    return {name:(text!=note and not verify(text,v,r)) for name,text in altered.items()}


def readlines(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def finish(model,rows,out,batch_size):
    out=Path(out)
    require(len({x["receipt"]["source"] for x in rows})==1,"Score different predictors separately")
    for r in rows:
        r["blind_visual"] = approved(r["visual_raw"])
        r["visual"] = compatible(r["blind_visual"], r["receipt"]["category"])
    final=[]
    for start in range(0,len(rows),batch_size):
        group=rows[start:start+batch_size]
        notes=list(compose(model,group))
        for row,note in zip(group,notes,strict=True):
            r=row["receipt"]
            row.update(verified=note, verified_pass=verify(note,row["visual"],r),
                       naive_screen=audit(row["naive"],r),verified_screen=audit(note,r),mutations=mutations(note,row))
        eligible=[row for row in group if row["receipt"]["pred"]!=row["receipt"]["base"]]
        cfs=[{**row,"receipt":changed(row["receipt"])} for row in eligible]
        for row,cf,fresh in zip(eligible,cfs,compose(model,cfs) if cfs else (),strict=True):
            r,g=row["receipt"],cf["receipt"]
            olddir=rel(r["pred"]-r["base"])
            newdir=rel(g["pred"]-g["base"])
            maskflip=r["mask_change"] in (0,None) or r["mask_change"]*g["mask_change"]<0
            row["counterfactual"]=dict(receipt=g,verified=fresh,
                stale_rejected=not verify(row["verified"],row["visual"],g),
                regenerated_valid=verify(fresh,row["visual"],g),
                side_reversed=olddir!=newdir and newdir+" the" in fresh,
                mask_reversed_if_applicable=maskflip)
        final.extend(group)
    with (out/"notes.jsonl").open("w") as f:
        for row in final:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    def summed(dicts):
        d=list(dicts)
        return {k:{"count":sum(bool(v[k]) for v in d if k in v),"eligible":sum(k in v for v in d)}
                for k in sorted({k for v in d for k in v})}
    edits=[r["receipt"]["mask_change"] for r in rows if r["receipt"]["mask_change"] is not None]
    res=dict(items=len(rows),source=rows[0]["receipt"]["source"], category_counts=dict(Counter(x["receipt"]["category"] for x in rows)),
             brand_status=dict(Counter(x["receipt"]["brand"] for x in rows)),
             mask_counts=dict(raised=sum(n>0 for n in edits),lowered=sum(n<0 for n in edits),unchanged=edits.count(0),unavailable=len(rows)-len(edits)),
             valid=sum(x["verified_pass"] for x in rows),
             category_conflict_suppressed=sum(x["blind_visual"]!=x["visual"] for x in rows),
             with_visual=sum(any(x["visual"].values()) for x in rows),
             visual_slots={k:sum(bool(r["visual"][k]) for r in rows) for k in rows[0]["visual"]},
             naive_screen=summed(x["naive_screen"] for x in rows),verified_screen=summed(x["verified_screen"] for x in rows),
             rejected_mutations=summed(x["mutations"] for x in rows),
             counterfactual=summed({k:v for k,v in x["counterfactual"].items() if type(v) is bool} for x in rows if "counterfactual" in x))
    (out/"metrics.json").write_text(json.dumps(res,indent=2)+"\n")
    return res
