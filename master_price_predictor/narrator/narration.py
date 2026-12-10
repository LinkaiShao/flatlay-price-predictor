"""Receipt-grounded sentence choices. Free model text is never published."""
import json
from core import (BRANDS, BRIDGE, LIMIT, NO_MASK, TEAM, compact, label, ranked,
                  require, usd, validate)
from vision import FIELDS, compatible


def rel(value):
    return "above" if value > 0 else "below" if value < 0 else "equal to"


def describe(obs):
    require(set(obs) == set(FIELDS), "Missing visual slot")
    for k,value in obs.items():
        require(value is None or value in FIELDS[k].values(), "Unsupported visual claim")
    visible = [value for value in obs.values() if value]
    if not visible:
        return "The photo reader could not identify a reliable visual detail."
    features = ", ".join(visible[:-1]) + " and " + visible[-1] if len(visible)>1 else visible[0]
    return "The garment appears to have " + features + "."


def clauses(r, obs):
    """The grounded sentence vocabulary. Fixed slots have one alternative; flexible slots have two."""
    validate(r)
    require(compatible(obs,r["category"])==obs,"Incompatible visual characteristic")
    base, pred = usd(r["base"]), usd(r["pred"])
    typ, stat, side = r["category"], r["stat"], rel(r["pred"]-r["base"])
    anchor = f"the {typ} training {stat} of {base}"
    parts = {
        "visual": [describe(obs)], "limit":[LIMIT],
        "price":[f"The model estimates {pred}, {side} {anchor}.",
                 f"For this {typ}, the estimate is {pred}. That is {side} {anchor}."],
        "brand":[BRANDS[r["brand"]]],
    }
    if r["interval"] is not None:
        a,b = map(usd,r["interval"])
        parts["range"]=[f"Its 80% price range is {a} to {b}."]
    for k in ranked(r):
        n = r["lines"][k]
        name = label(k)
        if n:
            verb,sign = ("added","+") if n>0 else ("removed","-")
            parts[k] = [f"{name} {verb} {usd(abs(n))}.", f"{name} contributed {sign}{usd(abs(n))}."]
        else:
            parts[k] = [f"{name} contributed {usd(0)}."]*2
    if r["source"] == TEAM:
        parts["bridge"] = [BRIDGE]
    else:
        parts["bridge"] = ["The numbered features are model coordinates. Their individual dollar effects have no named fabric or design interpretation."]
    delta = r["mask_change"]
    if delta is None:
        parts["mask"] = [NO_MASK]
    elif delta == 0:
        parts["mask"] = [f"Graying the logo left the estimate at {usd(r['original'])}."]
    else:
        orig,gray = usd(r["original"]),usd(r["grayed"])
        verb = "raised" if delta>0 else "lowered"
        parts["mask"] = [f"Graying the logo {verb} the estimate by {usd(abs(delta))}, from {orig} to {gray}.",
                         f"The original photo was priced at {orig}. With the logo grayed it was {gray}, a {'rise' if delta>0 else 'drop'} of {usd(abs(delta))}."]
    return parts


def sequence(r, lead):
    visual = ["visual","limit"]
    price = ["price"] + (["range"] if r["interval"] is not None else []) + ["brand"]
    return (visual+price if lead == 0 else price+visual) + ranked(r) + ["bridge","mask"]


def pick(model,prompts):
    """Score the two possible single-token continuations for each sentence decision."""
    messages = [[{"role":"user","content":[{"type":"text","text":p}]}] for p in prompts]
    encoded = [model.processor.apply_chat_template(m,add_generation_prompt=True) for m in messages]
    tokens = model.processor.tokenizer(encoded,padding=True,return_tensors="pt")
    ids = [model.processor.tokenizer.encode(c,add_special_tokens=False) for c in ("A","B")]
    require(all(len(x)==1 for x in ids) and ids[0]!=ids[1], "Expected single-token A and B")
    t = model.torch
    with t.inference_mode():
        scores=model.model(**tokens,use_cache=False,logits_to_keep=1).logits[:,-1,[x[0] for x in ids]]
    return scores.argmax(dim=1).tolist()


def compose(model, rows):
    banks = [clauses(r["receipt"],r["visual"]) for r in rows]
    prompts = []
    for row,bank in zip(rows,banks,strict=True):
        r=row["receipt"]
        evidence=json.dumps({"appearance":row["visual"],"receipt":compact(r)},ensure_ascii=False)
        choices=[
            (bank["visual"][0],bank["price"][1]),
            (" ".join(bank[k][0] for k in ranked(r))," ".join(bank[k][1] for k in ranked(r))),
            (bank["mask"][0],bank["mask"][-1]),
        ]
        for part, (a,b) in zip(("opening","factor explanation","closing"),choices):
            prompts.append(f"Write a garment price note using the evidence. Choose the clearest {part} for this item. Answer A or B.\n{evidence}\nA: {a}\nB: {b}")
    decisions = pick(model,prompts)
    for i, (row,bank) in enumerate(zip(rows,banks,strict=True)):
        lead, factors, mask = decisions[3*i:3*i+3]
        r=row["receipt"]
        def index(k):
            if k=="price": return lead
            if k in r["lines"]: return factors
            if k=="mask": return min(mask,len(bank[k])-1)
            return 0
        note="\n".join(bank[k][index(k)] for k in sequence(r,lead))
        require(verify(note,row["visual"],r),"Rejected narration")
        yield note


def verify(text, obs, r):
    """Decode the final text to clause roles and check all roles in order. Any extra token fails."""
    try:
        allowed=clauses(r,obs)
        lookup={sentence:k for k,forms in allowed.items() for sentence in forms}
        roles=[lookup[line] for line in text.split("\n")]
        return roles in (sequence(r,0),sequence(r,1))
    except (TypeError, ValueError, KeyError, ArithmeticError, AttributeError, IndexError):
        return False
