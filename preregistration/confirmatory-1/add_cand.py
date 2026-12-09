"""Builds a genscore `score` input carrying "cand": one list of token ids per answer
position, for the reference to report its log-probabilities of them.

Two sources:

    python -I add_cand.py view <score with --top N> <gen or tok jsonl> <out>
        an honest node's view: the ids of the top N tokens the reference itself
        reported on one backend (calibration: the other backend then scores them);

    python -I add_cand.py node <tok jsonl> <logprobs.jsonl> <vocab.json> <out> <node top out>
        a real node's view: its own tokens and top logprobs, served as bytes, mapped
        to ids through the reference vocabulary. The answer's ids then come from the
        node's own tokens rather than from re-tokenizing its text. Lines without
        logprobs, or with a token the vocabulary cannot map, keep the text's ids and
        get no "cand". <node top out> keeps the node's own logprobs, line for line.
"""
import json
import sys
from pathlib import Path


def lines(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def write(out, rows):
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def view(score_path, gen_path, out):
    rows = []
    for g, s in zip(lines(gen_path), lines(score_path)):
        rows.append({"i": g["i"], "prompt_tokens": g["prompt_tokens"], "response_tokens": g["response_tokens"],
                     "cand": [[t for t, _ in top] for top in s["top5"]]})
    write(out, rows)
    print(f"{len(rows)} answers with candidates")


def node(tok_path, lp_path, vocab_path, out, top_out):
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent / "identite")]  # next to this script, or the repo layout
    from word_margin import load_vocab
    ids = {}
    for token_id, data in enumerate(load_vocab(vocab_path)):
        ids.setdefault(data, token_id)
    rows, tops, mapped, unmapped = [], [], 0, 0
    for t, lp in zip(lines(tok_path), lines(lp_path)):
        row = {"i": t["i"], "prompt_tokens": t["prompt_tokens"], "response_tokens": t["response_tokens"]}
        top = None
        if lp:
            try:
                response = [ids[bytes(b)] for b in lp["tokens"]]
                cand = [[ids[bytes(b)] for b, _ in pos] for pos in lp["top"]]
                row.update({"response_tokens": response, "cand": cand})
                top = [[v for _, v in pos] for pos in lp["top"]]
                mapped += 1
            except KeyError:
                unmapped += 1
        rows.append(row)
        tops.append(top)
    write(out, rows)
    write(top_out, tops)
    print(f"{len(rows)} answers: {mapped} with the node's logprobs, {unmapped} not mappable to the vocabulary")


if __name__ == "__main__":
    if sys.argv[1] == "view":
        view(*sys.argv[2:5])
    else:
        node(*sys.argv[2:7])
