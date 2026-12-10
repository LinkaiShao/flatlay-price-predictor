"""Receive only pixels and a fixed question in the first stage."""
import re
from PIL import Image, ImageOps

FIELDS = {
    "cut": {"straight": "a straight cut", "fitted": "a fitted cut", "relaxed": "a relaxed cut",
            "flared": "a flared cut", "wide-leg": "a wide leg", "oversized": "a roomy cut", "sleeveless": "a sleeveless cut"},
    "tailoring": {"seams?": "visible seams", "pleats?|pleated": "visible pleats",
                  "quilted|quilting": "a quilted pattern", "darts?": "visible darts", "lapels?": "visible lapels"},
    "hardware": {"buttons?|buttoned": "visible buttons", "zipper|zippers|zippered": "a visible zipper",
                 "buckles?": "a visible buckle", "snaps?": "visible snaps"},
    "surface": {"matte": "a matte-looking surface", "shiny|glossy": "a glossy-looking surface",
                "textured|ribbed": "a textured-looking surface", "smooth": "a smooth-looking surface"},
}
QUESTIONS = {
    "cut": "Describe the garment's visible shape or silhouette in a few words. If unclear, say unclear.",
    "tailoring": "What seams, pleats, lapels or other tailoring can you see? Give only the clearest visible detail or say unclear.",
    "hardware": "Which fastener can you actually see on this garment? Name one visible fastener or say unclear.",
    "surface": "Describe only the surface appearance under this lighting. Give one visual adjective or say unclear. Do not identify a fiber.",
}


def photo(path):
    with Image.open(path) as im:
        return ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (256,256))


def extract(field, answer):
    # Decline ambiguous, negative, recited-option and speculative descriptions.
    for clause in re.split(r"[.!?;\n]", answer.casefold()):
        if re.search(r"\b(no|not|without|cannot|unclear|may|might|maybe|possibly|either|if|or|unable|can't|don't|hard to tell|difficult to)\b",clause):
            continue
        matches = list(dict.fromkeys(value for pattern, value in FIELDS[field].items() if re.search(r"\b(?:" + pattern + r")\b",clause)))
        if len(matches) == 1 or (matches and field == "cut" and "garment" in clause):
            return matches[0]
    return None

# Everyday construction terms that can be seen without inspecting a garment label.
FIELDS["cut"].update({
    "long[- ]sleeve(?:d|s)?": "long sleeves", "short[- ]sleeve(?:d|s)?": "short sleeves",
    "wide[- ]leg(?:ged)?": "a wide leg", "tapered": "a tapered cut", "cropped": "a cropped cut",
    "high[- ]waist(?:ed)?": "a high waist", "hooded|hood": "a hood", "high collar": "a high collar",
    "open[- ]front": "an open front", "v[- ]neck": "a V-neck", "knee[- ]length": "a knee-length cut",
    "elastic(?:ated)? waistband": "a gathered waistband", "belted": "a belted waist"})
FIELDS["tailoring"].update({"double[- ]breasted":"a double-breasted front",
                           "single[- ]breasted":"a single-breasted front",
                           "patch pockets?":"a patch pocket", "ruffles?|ruffled":"visible ruffles"})
FIELDS["hardware"].update({"drawstrings?":"a drawstring", "clasps?":"a clasp",
                         "hook[- ]and[- ]loop":"a hook-and-loop fastener"})
FIELDS["surface"].update({"sheen|lustrous":"a glossy-looking surface", "patterned":"a patterned surface"})


def approved(raw):
    # An unprompted detail from another answer is eligible. The cut question often elicits tailoring.
    result = {}
    for field in FIELDS:
        answers = [raw[field]] + [v for k,v in raw.items() if k!=field]
        result[field] = next((hit for answer in answers if (hit:=extract(field,answer))),None)
    return result

UPPER_BODY = {"long sleeves", "short sleeves", "a sleeveless cut", "a hood", "a high collar",
              "an open front", "a V-neck", "visible lapels", "a double-breasted front",
              "a single-breasted front"}


def compatible(visual, category):
    """Drop anatomically incompatible details only after image-only inference."""
    if category not in {"pants", "shorts"}:
        return dict(visual)
    return {slot: None if value in UPPER_BODY else value for slot,value in visual.items()}
