"""Report for external runs: accuracy per benchmark type, and LoCoMo token F1.

Reads an `eval.py --out` folder (`episodes.jsonl`). A probe counts as passed by its judged result
when one exists (judge-only probes), otherwise by its code result. LoCoMo F1 follows the paper's
QA metric (normalize, drop articles and punctuation, token-overlap F1; multi-hop answers split on
commas and averaged over gold parts), without stemming, so it can sit slightly below published F1.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

from memory_agent.schema import load_episodes
from memory_agent.scoring import parse_final

_ARTICLES = re.compile(r"\b(a|an|the|and)\b")


def _norm(text: str) -> list[str]:
    text = str(text).lower().replace(",", " ")
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return _ARTICLES.sub(" ", text).split()


def f1(prediction: str, gold: str) -> float:
    p, g = _norm(prediction), _norm(gold)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def locomo_f1(prediction: str, gold: str, nuance: str) -> float:
    if nuance == "LoCoMo-multi-hop":
        parts = [x for x in str(gold).split(",") if x.strip()]
        preds = [x for x in prediction.split(",") if x.strip()] or [prediction]
        return sum(max(f1(pr, gp) for pr in preds) for gp in parts) / max(len(parts), 1)
    if nuance == "LoCoMo-open-domain":
        gold = str(gold).split(";")[0]
    return f1(prediction, gold)


def _final_answers(row: dict, n_probes: int) -> list[str]:
    """The FINAL text of each probe conversation (the last `n_probes` conversations)."""
    out = []
    for conv in row["conversations"][-n_probes:]:
        reply = next(
            (m.get("content") or "" for m in reversed(conv) if m.get("role") == "assistant"), ""
        )
        final = parse_final(reply)
        out.append(final.text if final.found else "")
    return out


def report(run_dir: Path, data: Path | None = None, exclude: set[str] | None = None) -> dict:
    # split on "\n" only: str.splitlines also breaks on U+2028 and friends inside JSON strings
    rows = [json.loads(x) for x in (run_dir / "episodes.jsonl").read_text().split("\n") if x]
    saved: dict[str, list[dict]] = {}  # rejudge.py's judgments, kept beside the run
    if (run_dir / "judged.jsonl").exists():
        for x in (run_dir / "judged.jsonl").read_text().split("\n"):
            if x:
                row = json.loads(x)
                saved[row["episode_id"]] = row["results"]
    refs: dict[str, tuple[str, str]] = {}
    if data:
        for ep in load_episodes(data):
            for p in ep.probes:
                refs[p.id] = (p.check.reference_answer or "", p.nuance)
    by_type: dict[str, list[bool]] = defaultdict(list)
    f1s: dict[str, list[float]] = defaultdict(list)
    leaks = 0
    for row in rows:
        judged = {
            r["probe_id"]: r
            for r in row.get("judged_results") or saved.get(row["episode_id"]) or []
        }
        results = row["results"]
        finals = _final_answers(row, len(results)) if refs else [""] * len(results)
        for r, final in zip(results, finals, strict=True):
            if exclude and r["probe_id"] in exclude:
                continue
            r = judged.get(r["probe_id"], r)
            by_type[r["nuance"]].append(bool(r["passed"]))
            leaks += bool(r.get("leaked"))
            ref = refs.get(r["probe_id"])
            if ref and r["nuance"].startswith("LoCoMo-") and r["nuance"] != "LoCoMo-adversarial":
                f1s[r["nuance"]].append(locomo_f1(final, ref[0], r["nuance"]))

    def pct(xs: list) -> float:
        return round(100 * sum(xs) / len(xs), 1) if xs else None

    out: dict = {
        "run": str(run_dir),
        "accuracy": {k: {"n": len(v), "pct": pct(v)} for k, v in sorted(by_type.items())},
    }
    for bench in ("LME-", "LoCoMo-", "EXT-"):
        allv = [x for k, v in by_type.items() if k.startswith(bench) for x in v]
        if allv:
            out["accuracy"][f"{bench}overall"] = {"n": len(allv), "pct": pct(allv)}
    loc4 = [
        x
        for k, v in by_type.items()
        if k.startswith("LoCoMo-") and k != "LoCoMo-adversarial"
        for x in v
    ]
    if loc4:
        out["accuracy"]["LoCoMo-cat1-4"] = {"n": len(loc4), "pct": pct(loc4)}
    if f1s:
        out["locomo_f1"] = {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(f1s.items())}
        allf = [x for v in f1s.values() for x in v]
        out["locomo_f1"]["cat1-4"] = round(100 * sum(allf) / len(allf), 1)
    out["leaked_probes"] = leaks
    return out
