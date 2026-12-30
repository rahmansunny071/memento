"""SFT v4 set (DECISIONS 121, 123): short, targeted, on Memento's own passing answers.

    python -m sft.v4.build pick  --runs DIR... --train episodes_train.jsonl --n 200 --out fill.jsonl
    python -m sft.v4.build build --runs DIR... --fill DIR --old train-v3.jsonl --general general.jsonl \
        --train episodes_train.jsonl --held-out dev.jsonl test.jsonl final.jsonl --out train-v4.jsonl

`pick` writes the episodes that hold the most target probes Memento never passed, for DeepSeek.
`build` keeps only conversations that passed (code checks, or the reply-reading judge) and fills
one bucket per habit; Memento's own passes come first, DeepSeek's only where Memento has none:

- advice: preference and implied-preference answers that searched memory before answering;
- constraint: dish answers that name the allergy or diet and avoid it, after a search or with the
  constraint already in the pinned profile, plus the session where it was said and saved;
- date: date answers, plus the session where the phrase was saved as the right absolute date;
- saving: the sessions that hold a fact a later question needed, from runs where it passed;
- stop: answers found within 4 searches for questions where another attempt ran out of turns, or
  where the first search missed;
- old: SFT v3 rows for updates, forgetting and "never told", moved to prompt v3;
- general: SFT v3's general rows.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import sft_clean  # noqa: E402
import teacher  # noqa: E402
from memory_agent.episode import SYSTEM_PROMPTS, prompt_date  # noqa: E402
from memory_agent.schema import Episode, load_episodes  # noqa: E402
from memory_agent.scoring import parse_final  # noqa: E402
from memory_agent.text import contains  # noqa: E402
from sft.v3.build import MISS, drop_found_abstain, drop_secret_writes, read_jsonl  # noqa: E402
from sft.v3.contamination import Index  # noqa: E402

MEMENTO, DEEPSEEK = "Sajjadur/Qwen3-4B-Memento", "deepseek-ai/DeepSeek-V4-Pro"
SIZES = {"advice": 900, "constraint": 700, "date": 400, "saving": 600, "stop": 400, "old": 1500,
         "general": 500}  # fmt: skip
ADVICE = ("CM-preferences", "CM-implicit_connections")
FACTS = ("CM-user_facts", "CM-assistant_facts")
TARGETS = (*ADVICE, *FACTS, "P1-hard-constraint", "N10-relative-date")
MAX_SEARCHES, MAX_WORDS = 4, 260


def load_runs(folders: list[Path], agent: str) -> list[dict]:
    """Each run with `verdict` (probe id -> passed, the judge's where the code has none)."""
    runs = []
    for folder in folders:
        meta = json.loads((folder / "run.json").read_text())
        if (meta.get("lookup"), meta.get("prompt")) != ("v2", "v3"):
            raise SystemExit(f"{folder}: not a lookup v2, prompt v3 run")
        judged = {r["episode_id"]: r["results"] for r in read_jsonl(folder / "judged_reply.jsonl")}
        for run in read_jsonl(folder / "episodes.jsonl"):
            run["verdict"] = {r["probe_id"]: r["passed"] for r in judged[run["episode_id"]]}
            run["agent"], run["stage"] = agent, folder.name
            runs.append(run)
    return runs


def calls(messages: list[dict], name: str) -> list[dict]:
    return [c["function"] for m in messages for c in m.get("tool_calls") or []
            if c["function"]["name"] == name]  # fmt: skip


def finished(messages: list[dict]) -> bool:
    last = messages[-1]
    return last["role"] == "assistant" and not last.get("tool_calls") and bool(last["content"])


def tidy(messages: list[dict]) -> bool:
    """A probe answer worth copying: ends in one reply with a FINAL line, at most MAX_SEARCHES
    different searches, and not a long essay."""
    if not finished(messages) or not parse_final(messages[-1]["content"]).found:
        return False
    queries = [str(c["arguments"]).lower() for c in calls(messages, "memory_search")]
    return (len(queries) <= MAX_SEARCHES and len(set(queries)) == len(queries)
            and len(messages[-1]["content"].split()) <= MAX_WORDS)  # fmt: skip


def missed_first(messages: list[dict]) -> bool:
    tools = [m["content"] or "" for m in messages if m["role"] == "tool"]
    return len(tools) > 1 and tools[0].startswith(MISS)


def never_passed(runs: list[dict], episodes: dict[str, Episode]) -> dict[str, set[str]]:
    passed, seen = defaultdict(set), set()
    for run in runs:
        seen.add(run["episode_id"])
        passed[run["episode_id"]] |= {p for p, ok in run["verdict"].items() if ok}
    return {eid: {p.id for p in episodes[eid].probes
                  if p.nuance in TARGETS and p.id not in passed[eid]} for eid in seen}  # fmt: skip


def pick(runs: list[dict], episodes: dict[str, Episode], n: int) -> list[str]:
    gaps = never_passed(runs, episodes)
    ranked = sorted((e for e in gaps if gaps[e]), key=lambda e: (-len(gaps[e]), e))
    return ranked[:n]


def to_v3(messages: list[dict]) -> list[dict] | None:
    """A prompt-v2 conversation with prompt v3's system text and weekday; None if it has another."""
    text = messages[0]["content"]
    m = re.search(r"Today is (\d{4}-\d\d-\d\d)\.", text)
    if not m:
        return None
    date, hole = m.group(1), "\0"
    before, after = SYSTEM_PROMPTS["v2"].format(date=date, profile=hole).split(hole)
    if not text.startswith(before):
        return None
    profile = text[len(before) : len(text) - len(after)]
    system = SYSTEM_PROMPTS["v3"].format(date=prompt_date(date, "v3"), profile=profile)
    out = [{**messages[0], "content": system}, *messages[1:]]
    user = out[1]["content"]
    if f"from {date} has" in user:
        out[1] = {**out[1], "content": user.replace(f"from {date} has",
                                                    f"from {prompt_date(date, 'v3')} has", 1)}  # fmt: skip
    return out


def candidates(runs: list[dict], episodes: dict[str, Episode]) -> dict[str, dict]:
    """bucket -> key (what the row teaches) -> passing rows, in run order."""
    pools: dict[str, dict] = {b: defaultdict(list) for b in SIZES}
    ran_out = {(r["episode_id"], x["probe_id"]) for r in runs for x, c in zip(
        r["results"], r["conversations"][len(r["conversations"]) - len(r["results"]):],
        strict=True) if not finished(c)}  # fmt: skip
    for run in runs:
        ep = episodes[run["episode_id"]]
        first = len(run["conversations"]) - len(run["results"])
        probes = {p.id: p for p in ep.probes}
        clean_store = run["reward"].get("leak", 0) == 0
        for i, result in enumerate(run["results"]):
            probe = probes[result["probe_id"]]
            if not run["verdict"].get(probe.id) or result["leaked"]:
                continue
            row = teacher._sample(run, first + i, run["agent"])
            msgs, key = row["messages"], (ep.id, probe.id)
            searched = bool(calls(msgs, "memory_search"))
            good = tidy(msgs)
            if good and probe.nuance in ADVICE and searched:
                pools["advice"][key].append(row)
            elif good and probe.nuance == "P1-hard-constraint":
                words = probe.check.constraint_mentions
                in_profile = any(contains(msgs[0]["content"].split("Pinned profile:")[-1], w)
                                 for w in words)  # fmt: skip
                if searched or in_profile:
                    pools["constraint"][key].append(row)
            elif good and probe.nuance == "N10-relative-date":
                pools["date"][key].append(row)
            elif good and (key in ran_out or missed_first(msgs)):
                pools["stop"][key].append(row)
            if not clean_store:
                continue
            for j, session in enumerate(ep.sessions):
                msgs = run["conversations"][j]
                writes = [w for name in ("memory_save", "memory_update", "profile_write")
                          for w in calls(msgs, name)]  # fmt: skip
                if not finished(msgs) or not writes:
                    continue
                if probe.nuance == "N10-relative-date":
                    dates = probe.check.must_include[0]
                    if any(contains(str(w["arguments"]), d) for w in writes for d in dates):
                        row = teacher._sample(run, j, run["agent"])
                        pools["date"][(ep.id, f"s{j}")].append(row)
                elif probe.nuance == "P1-hard-constraint":
                    words = probe.check.constraint_mentions
                    said = any(t.inserted and contains(t.text, w) for t in session.turns
                               for w in words)  # fmt: skip
                    if said and any(
                        contains(str(x["arguments"]), w) for x in writes for w in words
                    ):
                        row = teacher._sample(run, j, run["agent"])
                        pools["constraint"][(ep.id, f"s{j}")].append(row)
                elif probe.nuance in FACTS and session.origin == "convomem_evidence":
                    pools["saving"][(ep.id, f"s{j}")].append(teacher._sample(run, j, run["agent"]))
    return pools


def draw(pool: dict, size: int, rng: random.Random, taken: set, per_key: int = 3) -> list[dict]:
    """Up to `size` rows, one per key before a second. Memento's rows stand for a key when it has
    any; the keys only DeepSeek passed come first, since they show what Memento can't do yet."""
    keys = sorted(pool)
    rng.shuffle(keys)
    ordered = {}
    for k in keys:
        rows = pool[k]
        own = [r for r in rows if r["generated_with"] == [MEMENTO]]
        ordered[k] = own or rows
    keys.sort(key=lambda k: ordered[k][0]["generated_with"] == [MEMENTO])  # stable: stays shuffled
    out = []
    for turn in range(per_key):
        for k in keys:
            if len(out) == size:
                return out
            if turn < len(ordered[k]):
                row = ordered[k][turn]
                text = sft_clean._text(row)
                if text not in taken:
                    taken.add(text)
                    out.append(row)
    return out


OLD_SHARES = {"update": 0.30, "abstain": 0.25, "forget": 0.15, "forget session": 0.15,
              "update session": 0.15}  # fmt: skip


def old_rows(
    rows: list[dict], size: int, rng: random.Random, shares: dict = OLD_SHARES
) -> list[dict]:
    """Update, forget and abstain answers plus sessions with an update or a forget call."""
    pools = defaultdict(list)
    for r in rows:
        if r["category"] in ("update", "forget", "abstain"):
            pools[r["category"]].append(r)
        elif r["category"] is None and calls(r["messages"], "memory_forget"):
            pools["forget session"].append(r)
        elif r["category"] is None and calls(r["messages"], "memory_update"):
            pools["update session"].append(r)
    out = []
    for name, share in shares.items():
        pool = [r for r in pools[name] if not r["id"].endswith(":x2")]
        rng.shuffle(pool)
        picked = []
        for r in pool:
            if len(picked) == round(size * share):
                break
            if any(contains(str(m.get("content")), "next Friday") for m in r["messages"]):
                continue  # the two-meaning phrase, saved as only one of them
            msgs = to_v3(r["messages"])
            if msgs and finished(msgs) and (r["probe_id"] is None or tidy(msgs)):
                picked.append({**r, "messages": msgs})
        out += picked
    return out


def build(args: argparse.Namespace) -> dict:
    episodes = {e.id: e for e in load_episodes(args.train)}
    runs = load_runs(args.runs, MEMENTO) + (load_runs(args.fill, DEEPSEEK) if args.fill else [])
    if any(r["episode_id"] not in episodes for r in runs):
        raise SystemExit("a run holds an episode outside the training split")
    rng = random.Random(args.seed)
    pools, taken, parts = candidates(runs, episodes), set(), {}
    for bucket in ("advice", "constraint", "date", "saving", "stop"):
        parts[bucket] = draw(pools[bucket], SIZES[bucket], rng, taken)
    parts["old"] = old_rows(read_jsonl(args.old), SIZES["old"], rng)
    general = read_jsonl(args.general)
    parts["general"] = rng.sample(general, min(SIZES["general"], len(general)))
    stats = {"available": {b: [len(p), sum(map(len, p.values()))] for b, p in pools.items() if p}}
    memory = [r for b, rows in parts.items() if b != "general" for r in rows]
    memory, stats["found_abstain"] = drop_found_abstain(memory, episodes)
    memory, stats["secret_writes"] = drop_secret_writes(memory, episodes)
    memory, dropped = sft_clean.clean(memory, keep_repeats=3)
    index = held_out_index(args.held_out)
    hits = [r["id"] for r in memory + parts["general"] if any(
        index.hit(part) for part in user_texts(r))]  # fmt: skip
    bad = set(hits)
    final = [r for r in memory + parts["general"] if r["id"] not in bad]
    rng.shuffle(final)
    keys = list(memory[0])
    final = [{k: r[k] for k in keys} for r in final]
    teacher.validate_sft_rows([r for r in final if r["category"] != "general"])
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in final)
    return {**stats, "per_bucket": {b: len(r) for b, r in parts.items()},
            "dropped_by_clean": dict(dropped), "contaminated": len(hits), "rows": len(final),
            "generated_with": Counter(m for r in final for m in r["generated_with"])}  # fmt: skip


def held_out_index(files: list[Path]) -> Index:
    """The conversations, ConvoMem questions and dish questions of dev, test and the final set. Our
    fixed templates ("What car do I drive now?...") are in every split by design, so they stay out."""
    index = Index()
    for path in files:
        for ep in load_episodes(path):
            index.add(path.name, [t.text for s in ep.sessions for t in s.turns if not t.inserted])
            index.add(path.name, [p.question for p in ep.probes
                                  if p.nuance.startswith(("CM-", "P1-"))])  # fmt: skip
    return index


def user_texts(row: dict) -> list[str]:
    """The question of a probe row, or each user line of a session row, without our own template."""
    text = next(m["content"] for m in row["messages"] if m["role"] == "user")
    if row["category"] == "general":
        return [text]
    if row["probe_id"]:
        return [text.split("\n\nAnswer the user.")[0]]
    lines = [x.split(": ", 1)[-1] for x in text.splitlines()]
    return [x for x in lines if len(x.split()) >= 13]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["pick", "build"])
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--fill", type=Path, nargs="+", default=None)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--old", type=Path)
    ap.add_argument("--general", type=Path)
    ap.add_argument("--held-out", type=Path, nargs="+", help="dev, test and final episode files")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.command == "build":
        print(json.dumps(build(args), indent=1))
        return
    episodes = {e.id: e for e in load_episodes(args.train)}
    runs = load_runs(args.runs, MEMENTO)
    ids = pick(runs, episodes, args.n)
    gaps = never_passed(runs, episodes)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(episodes[i].model_dump(mode="json"), ensure_ascii=False) + "\n"
                     for i in ids)  # fmt: skip
    nuance = {(e.id, p.id): p.nuance for e in episodes.values() for p in e.probes}
    print(json.dumps({"episodes_with_gaps": sum(map(bool, gaps.values())), "picked": len(ids),
                      "never_passed": Counter(nuance[e, p] for e, g in gaps.items() for p in g),
                      "covered": Counter(nuance[i, p] for i in ids for p in gaps[i])}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
