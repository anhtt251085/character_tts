"""Transcript error rates (spec section 7). Vietnamese diacritics always count."""
import re
import unicodedata

# Old and new placement of the same tone mark (hoà/hòa, thuỳ/thùy) are spelling
# variants of one syllable, not pronunciation errors.
_TONE = {}
for old, new in (("oà oá oả oã oạ", "òa óa ỏa õa ọa"), ("oè oé oẻ oẽ oẹ", "òe óe ỏe õe ọe"),
                 ("uỳ uý uỷ uỹ uỵ", "ùy úy ủy ũy ụy")):
    _TONE.update(zip(old.split(), new.split()))
_TONE_RE = re.compile(r"(?<!q)(" + "|".join(_TONE) + r")\b")


def normalize(text, lang):
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in text)
    if lang == "vi":
        text = _TONE_RE.sub(lambda m: _TONE[m[0]], text)
    return "".join(text.split()) if lang == "ja" else " ".join(text.split())


def edit_distance(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def error_rate(ref, hyp, lang, unit=None):
    """Words for English, whitespace syllables for Vietnamese, characters for Japanese."""
    unit = unit or ("char" if lang == "ja" else "word")
    ref, hyp = normalize(ref, lang), normalize(hyp, lang)
    ref, hyp = (ref.split(), hyp.split()) if unit == "word" else (ref, hyp)
    return edit_distance(ref, hyp) / len(ref)


def expand(form):
    """"{7|seven} {pm|p.m.}" gives every combination, innermost braces first.

    Recognisers mix digits and words freely; that is spelling, not a misreading.
    """
    slot = re.search(r"\{([^{}]*)\}", form)
    if not slot:
        return [form]
    forms = (f for alt in slot[1].split("|") for f in expand(form[:slot.start()] + alt + form[slot.end():]))
    return list(dict.fromkeys(forms))


def best_error(case, hyp, unit=None):
    """Lowest error over the written, spoken and pre-approved variant forms."""
    forms = [case["text"], case["spoken_text"], *(f for v in case.get("allowed_variants", []) for f in expand(v))]
    return min(error_rate(f, hyp, case["lang"], unit) for f in forms)
