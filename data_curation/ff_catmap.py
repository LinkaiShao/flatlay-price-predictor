"""Farfetch category -> coarse garment class, used only to VETO a VLM type that the retailer's own
category contradicts. Returns None when the category is ambiguous (e.g. 'Pre-Owned Tops', 'Denim')."""
import re
RULES = [  # first match wins; order matters ("T-Shirts" before "Shirts", "Shirt Jackets" before both)
    ("JACKET", r"suit.*jacket|dinner jacket"),          # suit jackets sold on their own
    ("PANTS",  r"suit trousers"),
    ("ONEPC",  r"jumpsuit|playsuit|dungaree|all-in-one"),
    ("SET",    r"\bsuits?\b|tuxedo|\bsets?\b|co-ord|two-piece|babygrow|onesie|romper"),
    ("UNDER",  r"brief|boxer|\bbras?\b|bodies|panties|underwear|shapewear|shorties|bikini|swimsuit|one-piece|slips|camisole|"
               r"nightdress|nightwear|dressing gown|robe|loungewear|sleepwear|pyjama|thong|bodysuit"),
    ("VEST",   r"waistcoat|gilet|vests?\b"),
    ("SHIRTJ", r"shirt jacket|overshirt"),
    ("TEE",    r"t-shirt|polo|jersey|tank top"),
    ("KNIT",   r"sweatshirt|hoodie|cardigan|sweater(?! dress)|knitwear|jumper"),
    ("DRESS",  r"dress|gown|tutu"),
    ("SKIRT",  r"skirt"),
    ("SHORTS", r"shorts|trunks"),
    ("PANTS",  r"pants|jeans|trousers|chinos|slacks|leggings|bottoms|joggers"),
    ("COAT",   r"coat|parka|trench|cape"),
    ("JACKET", r"jacket|blazer|bomber|windbreaker"),
    ("SHIRT",  r"shirt|blouse"),
    ("TOPX",   r"tunic|kaftan|cover-up|tops?\b"),
]
ALLOW = {  # VLM consensus type -> coarse category classes that do not contradict it (None = ambiguous)
    "JACKET": {"JACKET", "COAT", "SHIRTJ", None},
    "SHIRT":  {"SHIRT", "SHIRTJ", None},
    "PANTS":  {"PANTS", None},
    "SHORTS": {"SHORTS", None},
    "DRESS":  {"DRESS", None},
}
CONFIRM = {"JACKET": {"JACKET"}, "SHIRT": {"SHIRT"}, "PANTS": {"PANTS"}, "SHORTS": {"SHORTS"}, "DRESS": {"DRESS"}}
NON_GARMENT_DEPTS = {"Underwear & Socks", "Lingerie & Nightwear"}
TITLE_VETO = re.compile(r"\b(briefs?|boxers?|bikini|thong|swimsuit|bodysuit|two-piece|set(?!-))\b", re.I)

def coarse(path):
    if not path: return None
    if path[0] == "Pre-Owned" and len(path) > 1:
        sub = path[1].lower()
        return "SET" if "suit" in sub else None          # Pre-Owned Pants/Tops etc. mix several shapes
    cat = " ".join(path[1:]).lower() if len(path) > 1 else ""
    for name, rx in RULES:
        if re.search(rx, cat): return name
    return None

def veto(vlm_type, path, title):
    """Return a reason string if retailer metadata contradicts the VLM type, else None."""
    if path and path[0] in NON_GARMENT_DEPTS: return "dept:" + path[0]
    if TITLE_VETO.search(title or ""): return "title:" + TITLE_VETO.search(title).group(0).lower()
    c = coarse(path)
    if c not in ALLOW[vlm_type]: return f"category:{c}"
    return None

def confirms(vlm_type, path):
    return coarse(path) in CONFIRM[vlm_type]
