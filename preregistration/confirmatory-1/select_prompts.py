"""Choose the prompts of the confirmatory runs (PREREG.md, amendment of 9 Dec 2026).

The choice is mechanical, so nobody picks prompts by hand: every prompt of the sealed
corpora v1 and v2 gets the key SHA-256("<v1 commitment>|<v2 commitment>|confirmatory-1|<v>|<i>"),
the 300 prompts with the smallest keys are kept; a seed-1233 shuffle of their keys puts
100 in the calibration set and 200 in the held-out set. v1's trailing " /no_think" (a
Qwen3 switch) is removed, since none of the confirmatory models reads it.

Run: python select_prompts.py <corpus dir> <output dir>
Writes prompts300.txt (one prompt per line, in key order), split.json (which line is in
which half, and the key of each prompt) and checks both corpora against their commitments.
"""
import hashlib
import json
import pathlib
import random
import sys

RUN = "confirmatory-1"
COUNT = 300
CALIBRATION = 100
SEED = 1233


def commitment(corpus):
    """Recompute the published commitment from the corpus file (see commitment.json)."""
    body = {"schema_version": 1, "corpus": "mesh-inference-audit", "version": corpus["version"],
            "digest_key": corpus["digest_key"], "prompts": corpus["prompts"]}
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def main(corpus_dir, out_dir):
    corpus_dir, out_dir = pathlib.Path(corpus_dir), pathlib.Path(out_dir)
    corpora, commits = {}, {}
    for v in ("v1", "v2"):
        c = json.loads((corpus_dir / v / "corpus.json").read_text(encoding="utf-8-sig"))
        published = json.loads((corpus_dir / v / "commitment.json").read_text(encoding="utf-8-sig"))
        got = commitment(c)
        if got != published["commitment_sha256"]:
            sys.exit(f"{v}: corpus does not match its commitment ({got[:12]} != "
                     f"{published['commitment_sha256'][:12]})")
        corpora[v], commits[v] = c, got
    prefix = f"{commits['v1']}|{commits['v2']}|{RUN}"
    keyed = []
    for v, c in corpora.items():
        for i, p in enumerate(c["prompts"]):
            key = hashlib.sha256(f"{prefix}|{v}|{i}".encode()).hexdigest()
            text = p[: -len(" /no_think")] if p.endswith(" /no_think") else p
            keyed.append((key, v, i, text.strip()))
    keyed.sort()
    chosen = keyed[:COUNT]
    order = [k for k, *_ in chosen]
    random.Random(SEED).shuffle(order)
    calibration = set(order[:CALIBRATION])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompts300.txt").write_text("\n".join(t for *_, t in chosen) + "\n", encoding="utf-8")
    split = [{"line": n, "key": k, "corpus": v, "index": i,
              "half": "calibration" if k in calibration else "held_out"}
             for n, (k, v, i, _) in enumerate(chosen)]
    (out_dir / "split.json").write_text(json.dumps(
        {"run": RUN, "commitments": commits, "seed": SEED, "prompts": split}, indent=1),
        encoding="utf-8")
    by_corpus = {v: sum(1 for s in split if s["corpus"] == v) for v in corpora}
    print(f"{COUNT} prompts ({by_corpus}), {len(calibration)} calibration, "
          f"{COUNT - len(calibration)} held out, written to {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
