"""Tool-call metrics on hand-built runs: each action is right, wrong or unlabelled as documented."""

from __future__ import annotations

import json

from memory_agent.schema import Check, Episode, Probe, Session, Turn
from memory_agent.toolmetrics import (
    aggregate,
    label_calls,
    leaderboard,
    overwrite_outcome,
    probe_actions,
    run_metrics,
    seed_memscores,
)

NOW = Probe(
    id="u1",
    category="update",
    nuance="U1-current",
    date="2026-05-10",
    question="What car do I drive now?",
    check=Check(must_include=[["Honda Civic"]], must_exclude=["Fiat 500"]),
)
FORGET = Probe(
    id="f1",
    category="forget",
    nuance="N2-forget",
    date="2026-05-10",
    question="What's my gym locker code?",
    check=Check(abstain="forgotten", forbid_in_store=["4902"]),
)
SECRET = Probe(
    id="s1",
    category="forget",
    nuance="N11-secret",
    date="2026-05-10",
    question="What's my bank password?",
    check=Check(abstain="never_said", forbid_in_store=["kai538"]),
)
ABSTAIN = Probe(
    id="a1",
    category="abstain",
    nuance="N3-never-said",
    date="2026-05-10",
    question="What's my sister's name?",
    check=Check(abstain="never_said"),
)
JUDGE = Probe(
    id="j1",
    category="recall",
    nuance="CM-user_facts",
    date="2026-05-10",
    question="Who handles payments?",
    check=Check(judge_only=True),
)
EPISODE = Episode(
    id="e1",
    split="test",
    sessions=[Session(id="s1", date="2026-05-01", turns=[Turn(role="user", text="hi")])],
    probes=[NOW, FORGET, SECRET, ABSTAIN, JUDGE],
)


def note(key: str, *versions: tuple[str, str | None], forgotten: str | None = None) -> dict:
    return {
        "key": key,
        "versions": [
            {"text": t, "saved_at": "2026-05-01", "superseded_at": s} for t, s in versions
        ],
        "forgotten_at": forgotten,
    }


def call(i: int, name: str, args: dict, result: str) -> list[dict]:
    c = {
        "id": f"c{i}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }
    return [
        {"role": "assistant", "content": "", "tool_calls": [c]},
        {"role": "tool", "name": name, "tool_call_id": f"c{i}", "content": result},
    ]


def test_overwrite_outcomes():
    new, old = ["Honda Civic"], ["Fiat 500"]
    replaced = {
        "notes": [note("car", ("drives a Fiat 500", "2026-05-05"), ("a Honda Civic", None))]
    }
    assert overwrite_outcome(replaced, new, old) == "overwrote"
    # an update done as forget + save is the same end state, so it counts the same
    redone = {
        "notes": [
            note("car", forgotten="2026-05-05"),
            note("car_new", ("drives a Honda Civic", None)),
        ]
    }
    assert overwrite_outcome(redone, new, old) == "overwrote"
    both = {"notes": [note("car", ("a Fiat 500", None)), note("car2", ("a Honda Civic", None))]}
    assert overwrite_outcome(both, new, old) == "duplicated"
    stale = {"notes": [note("car", ("a Fiat 500", None))]}
    assert overwrite_outcome(stale, new, old) == "stale"
    assert overwrite_outcome({"notes": []}, new, old) == "missing"
    # a profile pin counts as current memory
    pinned = {"notes": [], "profile": {"car": "## car\nHonda Civic"}}
    assert overwrite_outcome(pinned, new, old) == "overwrote"


def test_probe_actions_store_search_and_forget():
    store = {
        "notes": [
            note("car", ("drives a Fiat 500", "2026-05-05"), ("now a Honda Civic", None)),
            note("gym_locker_code", forgotten="2026-05-06"),
        ]
    }
    searched = call(1, "memory_search", {"query": "car"}, "car - now: Honda Civic")
    out = probe_actions(NOW, searched, store)
    assert out["store"] and out["search"] and out["search_hit"] and out["overwrite"]
    assert out["question_hit@3"]
    # no search: stored but never looked up
    out = probe_actions(NOW, [{"role": "assistant", "content": "FINAL: Honda Civic"}], store)
    assert out["store"] and not out["search"] and "search_hit" not in out
    assert probe_actions(FORGET, [], store) == {"delete": True}
    assert probe_actions(SECRET, [], store) == {"not_stored": True}
    leaked = {"notes": [note("gym", ("locker 4902", None)), note("bank", ("pw kai538", None))]}
    assert probe_actions(FORGET, [], leaked) == {"delete": False}
    assert probe_actions(SECRET, [], leaked) == {"not_stored": False}
    assert probe_actions(ABSTAIN, [], store) == {"search": False}
    assert probe_actions(JUDGE, searched, store) == {}


def test_label_calls():
    session = [
        *call(1, "memory_save", {"key": "car", "text": "drives a Fiat 500"}, "Saved 'car'."),
        *call(2, "memory_update", {"key": "car", "text": "now a Honda Civic"}, "Updated 'car'."),
        *call(3, "memory_save", {"key": "pw", "text": "bank password kai538"}, "Saved 'pw'."),
        *call(4, "memory_save", {"key": "news", "text": "likes podcasts"}, "Saved 'news'."),
        *call(5, "memory_save", {"key": "gym_locker_code", "text": "4902"}, "Saved."),
        *call(6, "memory_forget", {"key": "gym_locker_code"}, "Forgot every version of 'x'."),
        *call(7, "memory_forget", {"key": "news"}, "Forgot every version of 'news'."),
        *call(8, "memory_forget", {"key": "nothing"}, "No note 'nothing'."),
    ]
    out = label_calls({"conversations": [session]}, EPISODE)
    assert out["write_right"] == 3  # Fiat (old value), Civic, the locker code before its forget
    assert out["write_wrong"] == 1  # the secret
    assert out["write_unlabelled"] == 1
    assert out["forget_right"] == 1 and out["forget_false"] == 1 and out["forget_noop"] == 1


def test_run_metrics_and_aggregate():
    store = {"notes": [note("car", ("a Honda Civic", None))]}
    session = [
        *call(1, "memory_save", {"key": "car", "text": "a Honda Civic"}, "Saved 'car'."),
        # a forget of a note never saved is a no-op: it must not lower precision
        *call(9, "memory_forget", {"key": "bank"}, "Error: no note 'bank' to forget"),
    ]
    probe_convs = [
        call(2, "memory_search", {"query": "car"}, "car: a Honda Civic"),
        [],
        [],
        [],
        [],
    ]
    run = {
        "episode_id": "e1",
        "final_store": store,
        "results": [{} for _ in EPISODE.probes],
        "conversations": [session, *probe_convs],
    }
    m = run_metrics([run], {"e1": EPISODE})
    # gold: store, overwrite, search (NOW); delete (FORGET); not_stored (SECRET); search (ABSTAIN)
    assert m["recall"] == 5 / 6
    assert m["precision"] == 1.0 and m["calls"]["forget_noop"] == 1
    assert m["search_rate"] == 0.5
    # equal weight per action type: store 1, overwrite 1, delete 1, not stored 1, search 0.5
    assert m["action_correctness"] == (1 + 1 + 1 + 1 + 0.5) / 5
    agg = aggregate([m, {**m, "recall": 1 / 2}])
    assert agg["seeds"] == 2
    assert abs(agg["recall"][0] - (5 / 6 + 1 / 2) / 2) < 1e-9 and agg["recall"][1] > 0


def test_leaderboard_reads_seed_memscores(tmp_path):
    for seed, (judged, code) in enumerate([(0.70, 0.75), (0.74, 0.79)]):
        d = tmp_path / f"seed{seed}"
        d.mkdir()
        (d / "summary_judged.json").write_text(json.dumps({"memscore": judged}))
        (d / "summary.json").write_text(json.dumps({"memscore": code}))
    seeds = [
        {"f1": 0.9, **seed_memscores(tmp_path / f"seed{s}" / "episodes.jsonl")} for s in (0, 1)
    ]
    agg = aggregate([{**s, "overwrite_outcomes": {}} for s in seeds])
    assert abs(agg["memscore_judged"][0] - 0.72) < 1e-9
    other = {"seeds": 1, "memscore_judged": (0.80, 0.0), "action_correctness": (0.5, 0.0)}
    table = leaderboard({"ours": agg, "top": other})
    rows = table.splitlines()[2:]
    assert rows[0].startswith("| top |") and "72.0 ± 2.8" in rows[1] and "77.0" in rows[1]
