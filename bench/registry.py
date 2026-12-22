"""Pin and hash candidate artifacts (stage S0).

    python -m bench.registry fetch VCP2 VNT3 MOSS4 QW06 --work .work
    python -m bench.registry report --work .work

`fetch` downloads weights and upstream code at the revisions in
configs/candidates.yaml. `report` hashes what is on disk and writes
reports/candidate_registry.yaml. Models run offline from these folders.
"""
import argparse
import subprocess
from pathlib import Path

from .io import load_config, sha256


def paths(model_id, work):
    """Local folders for one candidate: weights, codec (or None), code."""
    c, work = load_config("candidates")[model_id], Path(work).resolve()
    folder = lambda repo, rev: work / "models" / f"{repo.replace('/', '--')}--{rev[:12]}"
    codec = c.get("codec")
    return {
        "model_dir": folder(c["repo"], c["revision"]),
        "codec_dir": folder(codec["repo"], codec["revision"]) if codec else None,
        "code_dir": work / "code" / c["code"]["repo"].split("/")[1],
    }


def fetch(model_id, work):
    from huggingface_hub import snapshot_download

    c, p = load_config("candidates")[model_id], paths(model_id, work)
    snapshot_download(c["repo"], revision=c["revision"], local_dir=p["model_dir"], ignore_patterns=c.get("exclude"))
    if p["codec_dir"]:
        snapshot_download(c["codec"]["repo"], revision=c["codec"]["revision"], local_dir=p["codec_dir"])
    if not p["code_dir"].exists():
        git = lambda *a: subprocess.run(["git", "-C", str(p["code_dir"]), *a], check=True)
        p["code_dir"].mkdir(parents=True)
        git("init", "-q")
        git("remote", "add", "origin", f"https://github.com/{c['code']['repo']}")
        git("fetch", "-q", "--depth", "1", "origin", c["code"]["commit"])
        git("checkout", "-q", "FETCH_HEAD")


def hash_tree(folder):
    files = [f for f in sorted(Path(folder).rglob("*")) if f.is_file() and ".cache" not in f.parts]
    return {str(f.relative_to(folder)): {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in files}


def report(work, out):
    import yaml

    rows = {}
    for model_id, c in load_config("candidates").items():
        p = paths(model_id, work)
        row = {k: v for k, v in c.items() if k not in ("adapter", "env", "exclude")}
        row["artifacts"] = hash_tree(p["model_dir"]) if p["model_dir"].exists() else "not downloaded"
        if p["codec_dir"]:
            row["codec_artifacts"] = hash_tree(p["codec_dir"]) if p["codec_dir"].exists() else "not downloaded"
        licenses = sorted(p["code_dir"].glob("LICENSE*")) if p["code_dir"].exists() else []
        row["code_license_sha256"] = {f.name: sha256(f) for f in licenses}
        # Nobody has signed anything; a missing decision is never a pass.
        row["provenance_decision"] = row["counsel_decision"] = row["owner_signoff"] = "not validated"
        rows[model_id] = row
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(rows, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch", "report"])
    ap.add_argument("models", nargs="*")
    ap.add_argument("--work", default=".work")
    ap.add_argument("--out", default="reports/candidate_registry.yaml")
    a = ap.parse_args()
    if a.command == "fetch":
        for m in a.models:
            fetch(m, a.work)
            print("fetched", m)
    else:
        report(a.work, a.out)


if __name__ == "__main__":
    main()
