"""Full brand name. The crawler's `brand` field keeps only the first word ("Dolce", "Lauren")."""
import unicodedata
def full_brand(rec):
    nfc = lambda s: unicodedata.normalize("NFC", s or "")
    title = nfc(rec.get("title")); t = [l.strip() for l in (rec.get("description") or "").split("\n") if l.strip()]
    i = next((i for i, l in enumerate(t) if l.endswith(" Home")), None)
    cands = [nfc(l) for l in (t[i + 1:i + 8] if i is not None else []) if title.startswith(nfc(l) + " ")]
    return max(cands, key=len) if cands else nfc(rec.get("brand"))
