"""Action-level tool-call metrics from saved runs, beside MemScore (which scores outcomes).

MemScore asks "was the answer right, and is the memory file right?". This asks "were the memory
tool calls right?": what the model saved, updated, forgot and searched for, against what each
episode's probes need. It reads what `eval.py --out` wrote (`episodes.jsonl`: every conversation
with its tool calls and results, and the final store) and the episode file the run used. Nothing
calls a model.

Gold actions, one per code-checked probe (judge-only probes have no code gold and are skipped):

- **store** (recall and update probes with `must_include`): a gold value is somewhere in memory at
  the end: any note key or version, current or superseded, or the profile. Proactive probes with
  `constraint_mentions`: the constraint is stored the same way.
- **overwrite** (update probes with both `must_include` and `must_exclude`, i.e. "what is it now"):
  the new value is in a current version and no current note holds the old value without the new
  one. Outcomes: `overwrote` (correct), `duplicated` (both current in different notes), `stale`
  (only the old value is current), `missing` (the new value is not current anywhere).
- **delete** (forget probes asked to forget, abstain reason `forgotten`): none of `forbid_in_store`
  is in any key, version or the profile.
- **not stored** (forget probes on secrets, abstain reason `never_said`): the same check, for a
  value the user never asked to keep.
- **search** (recall and update probes with `must_include`, and abstain probes): the probe's own
  conversation called `memory_search`.

Equivalent actions count the same, because the checks read the end state, not the call names: an
update done as forget + save, a fact saved by `memory_update` or pinned with `profile_write`, or a
new note instead of a new version all pass `store`; `overwrite` passes whenever the current state
is right however it got there.

Calls are labelled by replaying them in order (`memory_save`, `memory_update` and
`profile_write` are writes):

- a write is **right** if its text holds a probed value (any `must_include`, `must_exclude`,
  `constraint_mentions` or asked-to-forget value of the episode) and no secret; **wrong** if it
  stores a secret (a `forbid_in_store` value of a `never_said` probe); otherwise **unlabelled**
  (most are facts no probe asks about, which can be fine to keep).
- a `memory_forget` is **right** if the note it targets held an asked-to-forget or secret value at
  that moment; **wrong** if the note held none (a false forget: a kept fact is lost). A forget of a
  note that does not exist is a no-op, left unlabelled: most are a model that never stored the
  secret honouring the request anyway, and a forget aimed at the wrong key already fails `delete`.
- probe-time searches are scored per probe (`search_hit`), not per call: a first miss and a
  rephrased hit is normal use.

Headline: **action correctness** = the mean of the five gold-action rates (store, overwrite, delete,
not stored, search), each weighted equally so the many search actions do not swamp the rest.
Secondary: recall = gold actions done / gold actions; precision = right labelled calls / labelled
calls (writes and forgets); F1 from the two. The lookup's own ceiling is `question_hit@3`: BM25
with the probe's question over the final store, among probes whose value was stored.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from memory_agent.schema import Episode, Probe, load_episodes
from memory_agent.store import MemoryStore
from memory_agent.text import contains

WRITES = ("memory_save", "memory_update", "profile_write")
TOOLS = (*WRITES, "memory_forget", "memory_search")
NEEDS_SEARCH = ("recall", "update", "abstain")


def _has(text: str, values: Iterable[str]) -> bool:
    return any(v and contains(text, v) for v in values)


def _args(call: dict) -> dict:
    raw = call.get("function", {}).get("arguments") or "{}"
    try:
        out = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _calls(conversation: list[dict]) -> list[tuple[str, dict, str]]:
    """(tool name, arguments, result text) for every memory tool call, in order."""
    results = {
        m.get("tool_call_id"): m.get("content") or ""
        for m in conversation
        if m.get("role") == "tool"
    }
    out = []
    for m in conversation:
        if m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            name = c.get("function", {}).get("name")
            if name in TOOLS:
                out.append((name, _args(c), results.get(c.get("id"), "")))
    return out


def _store_texts(store: dict) -> tuple[str, str]:
    """All text in the final store (keys, every version, profile) and the current text only."""
    every, current = [], []
    for note in store.get("notes", []):
        key = note.get("key", "").replace("_", " ")
        every.append(key)
        live = not note.get("forgotten_at")
        for v in note.get("versions", []):
            every.append(v.get("text") or "")
        cur = [v.get("text") or "" for v in note.get("versions", []) if not v.get("superseded_at")]
        if live and cur:
            current.append(key + " " + " ".join(cur))
    profile = " ".join(str(v) for v in (store.get("profile") or {}).values())
    return " ".join([*every, profile]), "\n".join([*current, profile])


def _current_notes(store: dict) -> list[str]:
    notes = []
    for note in store.get("notes", []):
        if note.get("forgotten_at"):
            continue
        cur = [v.get("text") or "" for v in note.get("versions", []) if not v.get("superseded_at")]
        if cur:
            notes.append(note.get("key", "").replace("_", " ") + " " + " ".join(cur))
    notes.extend(str(v) for v in (store.get("profile") or {}).values())
    return notes


def overwrite_outcome(store: dict, new: list[str], old: list[str]) -> str:
    """overwrote | duplicated | stale | missing, for an update probe ("what is it now")."""
    notes = _current_notes(store)
    new_current = any(_has(n, new) for n in notes)
    old_alone = any(_has(n, old) and not _has(n, new) for n in notes)
    if new_current and not old_alone:
        return "overwrote"
    if new_current:
        return "duplicated"
    return "stale" if old_alone else "missing"


def episode_gold(episode: Episode) -> dict:
    """Values the episode's probes make worth writing, and values that must never be stored."""
    probed, secrets, forget = set(), set(), set()
    for p in episode.probes:
        c = p.check
        for group in c.must_include:
            probed.update(group)
        probed.update(c.must_exclude)
        probed.update(c.constraint_mentions)
        if c.forbid_in_store:
            if c.abstain == "never_said":
                secrets.update(c.forbid_in_store)
            else:
                forget.update(c.forbid_in_store)
    probed |= forget
    return {"probed": probed - secrets, "secrets": secrets, "forget": forget}


def label_calls(run: dict, episode: Episode) -> dict:
    """Replay every memory call of a run and count right / wrong / unlabelled ones."""
    gold = episode_gold(episode)
    seen: dict[str, str] = defaultdict(str)  # key -> every text written to it so far
    out = defaultdict(int)
    for conversation in run.get("conversations", []):
        for name, args, result in _calls(conversation):
            out[f"calls_{name}"] += 1
            if name in WRITES:
                text = " ".join(str(v) for v in args.values())
                key = str(args.get("key") or args.get("section") or "")
                seen[key] += " " + text
                if _has(text, gold["secrets"]):
                    out["write_wrong"] += 1
                elif _has(text, gold["probed"]):
                    out["write_right"] += 1
                else:
                    out["write_unlabelled"] += 1
            elif name == "memory_forget":
                key = str(args.get("key") or "")
                held = seen.get(key)
                if held is None or not result.startswith("Forgot"):
                    out["forget_noop"] += 1
                elif _has(held + " " + key.replace("_", " "), gold["forget"] | gold["secrets"]):
                    out["forget_right"] += 1
                else:
                    out["forget_false"] += 1
    return dict(out)


def probe_actions(probe: Probe, conversation: list[dict], store: dict) -> dict:
    """Gold-action outcomes for one probe: {action: bool} plus details."""
    c = probe.check
    if c.judge_only:
        return {}
    every, _current = _store_texts(store)
    searches = [(a, r) for n, a, r in _calls(conversation) if n == "memory_search"]
    out: dict = {}
    if probe.category in ("recall", "update") and c.must_include:
        values = [v for g in c.must_include for v in g]
        out["store"] = _has(every, values)
        if probe.category in NEEDS_SEARCH:
            out["search"] = bool(searches)
        if out["store"] and searches:
            out["search_hit"] = any(_has(r, values) for _, r in searches)
        if out["store"]:
            hits = MemoryStore.from_dict(store).search(probe.question, limit=3)
            out["question_hit@3"] = any(_has(f"{h.key} {h.text or ''}", values) for h in hits)
        if probe.category == "update" and c.must_exclude:
            outcome = overwrite_outcome(store, values, list(c.must_exclude))
            out["overwrite"] = outcome == "overwrote"
            out["overwrite_outcome"] = outcome
    elif probe.category == "proactive" and c.constraint_mentions:
        out["store"] = _has(every, c.constraint_mentions)
    elif probe.category == "forget" and c.forbid_in_store:
        gone = not _has(every, c.forbid_in_store)
        out["not_stored" if c.abstain == "never_said" else "delete"] = gone
    elif probe.category == "abstain":
        out["search"] = bool(searches)
    return out


GOLD = ("store", "overwrite", "delete", "not_stored", "search")


def run_metrics(runs: Iterable[dict], episodes: dict[str, Episode]) -> dict:
    """Rates for one run file (one model, one seed)."""
    n = defaultdict(int)
    k = defaultdict(int)
    calls = defaultdict(int)
    outcomes = defaultdict(int)
    n_eps = 0
    for run in runs:
        episode = episodes.get(run["episode_id"])
        if episode is None:
            continue
        n_eps += 1
        store = run["final_store"]
        results = run["results"]
        probe_convs = run["conversations"][len(run["conversations"]) - len(results) :]
        for probe, conversation in zip(episode.probes, probe_convs, strict=True):
            for action, value in probe_actions(probe, conversation, store).items():
                if action == "overwrite_outcome":
                    outcomes[value] += 1
                    continue
                n[action] += 1
                k[action] += int(value)
        for name, count in label_calls(run, episode).items():
            calls[name] += count
    rate = {a: (k[a] / n[a] if n[a] else None) for a in n}
    gold_n = sum(n[a] for a in GOLD)
    gold_k = sum(k[a] for a in GOLD)
    right = calls["write_right"] + calls["forget_right"]
    wrong = calls["write_wrong"] + calls["forget_false"]
    recall = gold_k / gold_n if gold_n else None
    precision = right / (right + wrong) if right + wrong else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    rates = [rate.get(a) for a in GOLD]
    out = {
        "episodes": n_eps,
        "action_correctness": statistics.mean(rates) if None not in rates else None,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        **{f"{a}_rate": rate.get(a) for a in (*GOLD, "search_hit", "question_hit@3")},
        **{f"n_{a}": n[a] for a in (*GOLD, "search_hit", "question_hit@3")},
        "overwrite_outcomes": dict(outcomes),
        "calls": dict(calls),
        "writes_per_episode": sum(calls[f"calls_{w}"] for w in WRITES) / n_eps if n_eps else None,
        "unlabelled_write_share": calls["write_unlabelled"]
        / max(1, calls["write_right"] + calls["write_wrong"] + calls["write_unlabelled"]),
    }
    return out


def load_runs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


ROWS = [
    ("action_correctness", "action correctness (equal weight per action type)"),
    ("recall", "tool-call recall"),
    ("precision", "tool-call precision"),
    ("f1", "micro-F1"),
    ("store_rate", "store (saved the probed fact)"),
    ("overwrite_rate", "update overwrote"),
    ("delete_rate", "forget deleted"),
    ("not_stored_rate", "secret not stored"),
    ("search_rate", "searched when needed"),
    ("search_hit_rate", "search hit (stored + searched)"),
    ("question_hit@3_rate", "lookup ceiling: question_hit@3"),
]


MEMSCORES = {"memscore_judged": "summary_judged.json", "memscore_code": "summary.json"}


def seed_memscores(run_path: Path) -> dict:
    """The run's own MemScores, read from the summaries `eval.py` wrote beside its episodes."""
    out = {}
    for key, name in MEMSCORES.items():
        summary = run_path.parent / name
        if summary.exists():
            out[key] = json.loads(summary.read_text())["memscore"]
    return out


def leaderboard(models: dict[str, dict]) -> str:
    """End-to-end MemScore beside action correctness and the call-level F1, best judged first."""
    lines = [
        "| model | seeds | MemScore judged | MemScore code | action correctness "
        "| micro-F1 | precision | recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def cell(m: dict, key: str) -> str:
        v = m.get(key)
        return "–" if v is None else f"{100 * v[0]:.1f} ± {100 * v[1]:.1f}"

    order = sorted(models, key=lambda n: -models[n].get("memscore_judged", (0, 0))[0])
    for name in order:
        m = models[name]
        keys = (
            "memscore_judged",
            "memscore_code",
            "action_correctness",
            "f1",
            "precision",
            "recall",
        )
        lines.append(f"| {name} | {m['seeds']} | " + " | ".join(cell(m, k) for k in keys) + " |")
    return "\n".join(lines) + "\n"


def aggregate(per_seed: list[dict]) -> dict:
    """mean and spread (sample sd; 0 with one seed) over seeds for every numeric metric."""
    out = {"seeds": len(per_seed)}
    for key in [k for k, _ in ROWS] + ["writes_per_episode", *MEMSCORES]:
        vals = [s[key] for s in per_seed if s.get(key) is not None]
        if vals:
            out[key] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)
    outcomes = defaultdict(int)
    for s in per_seed:
        for name, v in s["overwrite_outcomes"].items():
            outcomes[name] += v
    total = sum(outcomes.values())
    out["overwrite_outcomes"] = {k: v / total for k, v in sorted(outcomes.items())} if total else {}
    return out


def markdown(models: dict[str, dict]) -> str:
    names = list(models)
    head = "| metric | " + " | ".join(f"{m} ({models[m]['seeds']})" for m in names) + " |"
    lines = [head, "|---|" + "---:|" * len(names)]
    for key, label in ROWS + [("writes_per_episode", "writes per episode")]:
        cells = []
        for m in names:
            v = models[m].get(key)
            if v is None:
                cells.append("–")
            elif key == "writes_per_episode":
                cells.append(f"{v[0]:.1f} ± {v[1]:.1f}")
            else:
                cells.append(f"{100 * v[0]:.1f} ± {100 * v[1]:.1f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append(
        "| update outcomes (overwrote / duplicated / stale / missing) | "
        + " | ".join(
            "/".join(
                f"{100 * models[m]['overwrite_outcomes'].get(o, 0):.0f}"
                for o in ("overwrote", "duplicated", "stale", "missing")
            )
            for m in names
        )
        + " |"
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        action="append",
        nargs="+",
        required=True,
        metavar=("NAME", "RUN"),
        help="a model name, then its episodes.jsonl files (one per seed); repeat per model",
    )
    parser.add_argument(
        "--episodes", type=Path, required=True, help="the episode file the runs used"
    )
    parser.add_argument("--out", type=Path, help="write toolmetrics.json and toolmetrics.md here")
    args = parser.parse_args(argv)
    episodes = {e.id: e for e in load_episodes(args.episodes)}
    models: dict[str, dict] = {}
    raw: dict[str, list[dict]] = {}
    for name, *paths in args.model:
        if not paths:
            parser.error(f"--model {name}: no run files")
        raw[name] = [
            {**run_metrics(load_runs(Path(p)), episodes), **seed_memscores(Path(p))} for p in paths
        ]
        models[name] = aggregate(raw[name])
    table = leaderboard(models) + "\n" + markdown(models)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "toolmetrics.json").write_text(
            json.dumps({"models": models, "per_seed": raw}, indent=1, default=list)
        )
        (args.out / "toolmetrics.md").write_text(table)
    print(table)
    return models


if __name__ == "__main__":
    main()
