"""The SFT v4 builder: what a kept row must show (DECISIONS 123)."""

from __future__ import annotations

import random

from memory_agent.episode import SYSTEM_PROMPTS, prompt_date, system_message
from memory_agent.store import MemoryStore
from sft.v4 import build as b


def call(name, args="{}"):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": name, "arguments": args}}
        ],
    }


def convo(*queries, reply="Go.\nFINAL: Go"):
    out = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    for q in queries:
        out += [call("memory_search", q), {"role": "tool", "content": "note"}]
    return [*out, {"role": "assistant", "content": reply}]


def test_tidy_wants_few_distinct_searches_and_a_final_line():
    assert b.tidy(convo("a", "b"))
    assert not b.tidy(convo("a", "a"))
    assert not b.tidy(convo(*"abcde"))
    assert not b.tidy(convo("a", reply="Go."))
    assert not b.tidy(convo("a")[:-1])


def test_to_v3_matches_a_real_v3_system_message():
    store = MemoryStore()
    old = system_message(store, "2026-07-07", "v2")
    user = {"role": "user", "content": "The session from 2026-07-07 has ended."}
    new = b.to_v3([old, user])
    assert new[0] == system_message(store, "2026-07-07", "v3")
    assert new[1]["content"] == "The session from Tuesday, 2026-07-07 has ended."
    assert b.to_v3([system_message(store, "2026-07-07", "v1"), user]) is None
    assert prompt_date("2026-07-07", "v3") in new[0]["content"] and "v3" in SYSTEM_PROMPTS


def test_draw_prefers_memento_and_spreads_over_keys():
    def row(text, who):
        return {"messages": convo(text), "generated_with": [who]}

    pool = {
        "k1": [row("a", b.DEEPSEEK), row("b", b.MEMENTO), row("c", b.MEMENTO)],
        "k2": [row("d", b.DEEPSEEK)],
    }
    got = b.draw(pool, 2, random.Random(0), set())
    assert [r["generated_with"][0] for r in got] == [b.DEEPSEEK, b.MEMENTO]
    assert len(b.draw(pool, 9, random.Random(0), set())) == 3


def test_v5_pairs_each_never_told_row_with_the_closest_answered_question():
    from sft.v5 import build as v5

    never = [("n1", {"id": "n1"}, "What car do I drive?")]
    answered = [
        ("a1", {"id": "a1"}, "Where do I work now?"),
        ("a2", {"id": "a2"}, "What car do I drive now?"),
    ]
    assert [r["id"] for r in v5.pair_up(never, answered, 5, random.Random(0))] == ["n1", "a2"]


def test_v5_counts_memento_passes_per_question():
    from sft.v5 import build as v5

    runs = [
        {"episode_id": "e", "verdict": {"p": True}},
        {"episode_id": "e", "verdict": {"p": False}},
    ]
    assert v5.pass_counts(runs)["e", "p"] == (1, 2)
