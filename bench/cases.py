"""Expand prompts x references into an E0 or E1 case list (spec section 5).

    python -m bench.cases E1 --references private/references.jsonl --out private/cases_e1.jsonl

One reference record per line:
  reference_group, speaker_id, lang, seconds (3|10|30), condition (clean|noisy),
  path, text, session_id, rights_id, split
"""
import argparse
from collections import defaultdict
from pathlib import Path

from .io import read_jsonl, sha256, write_jsonl

REQUIRED = ("reference_group", "speaker_id", "lang", "seconds", "condition", "path", "session_id", "rights_id", "split")
PROMPTS = Path(__file__).parent / "manifests" / "dev_prompts.jsonl"
E1_EXTRA = ("01", "03", "05", "09")  # prompts repeated at 3/30 s, noisy, second seed


def load_references(path):
    refs = read_jsonl(path)
    for r in refs:
        missing = [k for k in REQUIRED if r.get(k) in (None, "")]
        if missing:
            raise ValueError(f"reference {r.get('reference_group')}: missing {missing}")
        if r["split"] != "dev":
            raise ValueError(f"reference {r['reference_group']}: split {r['split']!r} may not enter a dev run")
        r["path"] = str((Path(path).parent / r["path"]).resolve())
        r["reference_sha256"] = sha256(r["path"])
    return refs


def build(stage, prompts, refs):
    by_speaker = defaultdict(dict)
    for r in refs:
        by_speaker[(r["lang"], r["speaker_id"])][(r["condition"], r["seconds"])] = r

    def case(p, r, seed, variant):
        return {
            "case_id": f"{p['prompt_id']}__{r['speaker_id']}__{variant}",
            "stage": stage, "variant": variant, "request_seed": seed,
            **{k: v for k, v in p.items() if k != "e0"},
            "speaker_id": r["speaker_id"], "reference_group": r["reference_group"],
            "reference_seconds": r["seconds"], "condition": r["condition"],
            "reference_audio": r["path"], "reference_text": r.get("text"),
            "reference_sha256": r["reference_sha256"], "rights_id": r["rights_id"],
        }

    cases, seen = [], set()
    for (lang, _), pool in sorted(by_speaker.items()):
        main = pool.get(("clean", 10))
        if main is None:
            raise ValueError(f"{lang}: every speaker needs a clean 10 s reference")
        if stage == "E0" and lang in seen:
            continue  # E0 is 10 utterances per locale, one speaker
        seen.add(lang)
        for p in (p for p in prompts if p["lang"] == lang):
            if stage == "E0":
                if p["e0"]:
                    cases.append(case(p, main, 1, "ref10"))
                continue
            cases.append(case(p, main, 1, "ref10"))
            if p["prompt_id"].split("_")[1] in E1_EXTRA:
                cases.append(case(p, main, 2, "ref10_seed2"))
                for key, name in ((("clean", 3), "ref3"), (("clean", 30), "ref30"), (("noisy", 10), "noisy10")):
                    if key not in pool:
                        raise ValueError(f"{main['speaker_id']}: E1 needs a {key} reference")
                    cases.append(case(p, pool[key], 1, name))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["E0", "E1"])
    ap.add_argument("--references", required=True)
    ap.add_argument("--prompts", default=PROMPTS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cases = build(a.stage, read_jsonl(a.prompts), load_references(a.references))
    write_jsonl(a.out, cases)
    print(f"{len(cases)} cases -> {a.out}")


if __name__ == "__main__":
    main()
