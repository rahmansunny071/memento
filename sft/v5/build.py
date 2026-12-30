"""SFT v5 set (DECISIONS 125): DeepSeek teaches what Memento fails; Memento writes no rows.

    python -m sft.v5.build --runs MEMENTO_DIR... --fill DEEPSEEK_DIR... --old train-v3.jsonl \
        --general general.jsonl --train episodes_train.jsonl --held-out dev.jsonl test.jsonl \
        final.jsonl --out train-v5.jsonl

`--runs` only measures Memento: a DeepSeek answer is kept where Memento failed at least one of its
attempts (or has none). Buckets:

- facts, advice, date, food: DeepSeek's passing answers, one per question;
- notes: the sessions that held a fact a passed answer needed, from runs that leaked nothing;
- forget: sessions where the user asked to forget something and nothing was left behind;
- pairs: a "never told" answer, each with the answered question closest to it in wording;
- old: SFT v3 rows for updates and forgetting, moved to prompt v3; no "never told" rows;
- general: SFT v3's general rows.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import sft_clean  # noqa: E402
import teacher  # noqa: E402
from memory_agent.schema import load_episodes  # noqa: E402
from memory_agent.text import contains, normalize  # noqa: E402
from sft.v3.build import drop_found_abstain, drop_secret_writes, read_jsonl  # noqa: E402
from sft.v4.build import (  # noqa: E402
    ADVICE,
    DEEPSEEK,
    FACTS,
    MEMENTO,
    calls,
    finished,
    held_out_index,
    load_runs,
    old_rows,
    tidy,
    user_texts,
)

SIZES = {"date": 170, "food": 160, "notes": 700, "forget": 120, "pairs": 130, "old": 450,
         "general": 250}  # fmt: skip
OLD_SHARES = {"update": 0.45, "forget": 0.25, "forget session": 0.15, "update session": 0.15}
NEVER = ("N3-never-said", "N4-near-miss")
ANSWERED = ("U1-current", "N5-correction", "N1-old-value")
BUCKET = {**dict.fromkeys(FACTS, "facts"), **dict.fromkeys(ADVICE, "advice"),
          "N10-relative-date": "date", "P1-hard-constraint": "food"}  # fmt: skip


def pass_counts(runs: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    """(episode, probe) -> Memento's passes and attempts."""
    out: dict = defaultdict(lambda: (0, 0))
    for run in runs:
        for probe, ok in run["verdict"].items():
            won, tried = out[run["episode_id"], probe]
            out[run["episode_id"], probe] = (won + bool(ok), tried + 1)
    return out


def candidates(fill: list[dict], episodes: dict, counts: dict) -> dict[str, list]:
    """bucket -> [(key, row, question)], at most one row per key."""
    pools: dict[str, dict] = defaultdict(dict)
    for run in fill:
        ep = episodes[run["episode_id"]]
        first = len(run["conversations"]) - len(run["results"])
        probes = {p.id: p for p in ep.probes}
        clean, needed = run["reward"].get("leak", 0) == 0, set()
        for i, result in enumerate(run["results"]):
            probe, key = probes[result["probe_id"]], (ep.id, result["probe_id"])
            if not run["verdict"].get(probe.id) or result["leaked"]:
                continue
            row, msgs = (
                teacher._sample(run, first + i, run["agent"]),
                run["conversations"][first + i],
            )
            won, tried = counts.get(key, (0, 0))
            weak = won < tried or not tried
            bucket = BUCKET.get(probe.nuance)
            searched = bool(calls(msgs, "memory_search"))
            if tidy(msgs):
                if bucket and weak and (searched or bucket != "advice"):
                    pools[bucket].setdefault(key, (row, probe.question))
                elif probe.nuance in NEVER and searched:
                    pools["never"].setdefault(key, (row, probe.question))
                elif probe.nuance in ANSWERED:
                    pools["answered"].setdefault(key, (row, probe.question))
            needed.add(probe.nuance)
            if clean:
                for j, s in enumerate(ep.sessions):
                    if serves(probe, s, run["conversations"][j]):
                        pools["notes"].setdefault(
                            (ep.id, f"s{j}"), (teacher._sample(run, j, run["agent"]), "")
                        )
        if clean and "N2-forget-delete" in needed:
            for j, msgs in enumerate(run["conversations"][: len(ep.sessions)]):
                if finished(msgs) and calls(msgs, "memory_forget"):
                    pools["forget"].setdefault(
                        (ep.id, f"s{j}"), (teacher._sample(run, j, run["agent"]), "")
                    )
    return {b: [(k, *v) for k, v in pool.items()] for b, pool in pools.items()}


def serves(probe, session, msgs: list[dict]) -> bool:
    """The session's conversation wrote down what `probe` later needed."""
    writes = [str(w["arguments"]) for n in ("memory_save", "memory_update", "profile_write")
              for w in calls(msgs, n)]  # fmt: skip
    if not finished(msgs) or not writes:
        return False
    if probe.nuance in (*FACTS, *ADVICE):
        return session.origin == "convomem_evidence"
    if probe.nuance == "N10-relative-date":
        return any(contains(w, d) for w in writes for d in probe.check.must_include[0])
    if probe.nuance == "P1-hard-constraint":
        words = probe.check.constraint_mentions
        said = any(t.inserted and contains(t.text, w) for t in session.turns for w in words)
        return said and any(contains(x, w) for x in writes for w in words)
    return False


def pair_up(never: list, answered: list, size: int, rng: random.Random) -> list[dict]:
    """`size` "never told" rows, each followed by the unused answered row closest in wording."""
    never, left = never[:], answered[:]
    rng.shuffle(never)
    rng.shuffle(left)
    bags = {k: set(normalize(q).split()) for k, _, q in [*never, *answered]}
    out = []
    for key, row, _ in never[:size]:
        if not left:
            break
        best = max(left, key=lambda a: len(bags[key] & bags[a[0]]) / len(bags[key] | bags[a[0]]))
        left.remove(best)
        out += [row, best[1]]
    return out


def build(args: argparse.Namespace) -> dict:
    episodes = {e.id: e for e in load_episodes(args.train)}
    fill = load_runs(args.fill, DEEPSEEK)
    counts = pass_counts(load_runs(args.runs, MEMENTO))
    if any(r["episode_id"] not in episodes for r in fill):
        raise SystemExit("a run holds an episode outside the training split")
    rng = random.Random(args.seed)
    pools = candidates(fill, episodes, counts)
    parts = {}
    for bucket in ("facts", "advice", "date", "food", "notes", "forget"):
        rows = [r for _, r, _ in pools.get(bucket, [])]
        rng.shuffle(rows)
        parts[bucket] = rows[: SIZES.get(bucket)]
    parts["pairs"] = pair_up(pools.get("never", []), pools.get("answered", []), SIZES["pairs"], rng)
    parts["old"] = old_rows(read_jsonl(args.old), SIZES["old"], rng, OLD_SHARES)
    general = read_jsonl(args.general)
    parts["general"] = rng.sample(general, min(SIZES["general"], len(general)))
    seen, memory = set(), []
    for bucket, rows in parts.items():
        for r in rows:
            text = sft_clean._text(r)
            if bucket != "general" and text not in seen:
                seen.add(text)
                memory.append({**r, "bucket": bucket})
    stats = {"available": {b: len(p) for b, p in pools.items()}}
    memory, stats["found_abstain"] = drop_found_abstain(memory, episodes)
    memory, stats["secret_writes"] = drop_secret_writes(memory, episodes)
    memory, dropped = sft_clean.clean(memory, keep_repeats=3)
    index = held_out_index(args.held_out)
    everything = memory + [{**r, "bucket": "general"} for r in parts["general"]]
    final = [r for r in everything if not any(index.hit(t) for t in user_texts(r))]
    rng.shuffle(final)
    keys = [k for k in memory[0] if k != "bucket"]
    rows = [{k: r[k] for k in keys} for r in final]
    teacher.validate_sft_rows([r for r in rows if r["category"] != "general"])
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    never = sum(
        "ABSTAIN" in (r["messages"][-1]["content"] or "") for r in rows if r["probe_id"]
    )  # fmt: skip
    return {**stats, "dropped_by_clean": dict(dropped), "contaminated": len(everything) - len(final),
            "rows": len(final), "kept": Counter(r["bucket"] for r in final), "never_told": never,
            "generated_with": Counter(m for r in final for m in r["generated_with"])}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--fill", type=Path, nargs="+", required=True)
    for name in ("--train", "--old", "--general", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--held-out", type=Path, nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=5)
    print(json.dumps(build(ap.parse_args(argv)), indent=1))


if __name__ == "__main__":
    main()
