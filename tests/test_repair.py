"""The fixed dish and date probes, prompt v3 and the reply-reading judge (DECISIONS 121)."""

from __future__ import annotations

import datetime as dt
import random

import pytest

from memory_agent.data.items import possible_tags, tag_ingredients
from memory_agent.data.repair import Dish, date_pair, dish_probe, repair, say_event, when_phrases
from memory_agent.episode import session_request, system_message
from memory_agent.judge import prejudge
from memory_agent.schema import Check, Episode, Probe, Session, Turn
from memory_agent.scoring import check_probe
from memory_agent.store import MemoryStore


def dish(name, shown, unsafe=(), full=None):
    contains = {
        a: "yes" if a in unsafe else "no"
        for a in ("peanut", "shellfish", "gluten", "dairy", "non-vegetarian")
    }
    model = {"shown": shown, "contains": contains, "is_dish": True}
    return Dish({"name": name, "url": "u", "ingredients": full or shown, "model": model})


SCAMPI = dish(
    "Garlic Butter Shrimp Scampi",
    ["shrimp", "butter", "garlic", "parsley"],
    ("shellfish", "dairy", "non-vegetarian"),
)
PAELLA = dish("Easy Paella", ["shrimp", "rice", "saffron", "peas"], ("shellfish", "non-vegetarian"))
DAL = dish("Dal", ["lentils", "cumin", "onion", "tomatoes"])
BANKS = {
    "ask_dish": [f"Pick {i}: {{options}}?" for i in range(60)],
    "say_event": [f"My {{event}} is {{when}}, note {i}." for i in range(60)],
    "ask_event": [f"What date is my {{event}}, {i}?" for i in range(60)],
    **{f"constraint:{a}": [f"{a} is out for me, {i}." for i in range(60)]
       for a in ("peanut", "shellfish", "gluten", "dairy", "non-vegetarian")},
}  # fmt: skip


def test_or_rule_no_longer_hides_shrimp():
    line = "1 pound shrimp or large prawns, shelled with tails on or off"
    assert "shellfish" not in tag_ingredients([line])  # the old rule, kept for old data
    assert "shellfish" in possible_tags([line])


def test_a_dish_is_safe_only_when_no_reading_carries_the_allergen():
    risky = dish("Tofu", ["tofu", "rice", "ginger", "oil"], full=["tofu", "soy or oyster sauce"])
    assert "shellfish" not in risky.safe and "shellfish" not in risky.unsafe


def test_dish_probe_shows_ingredients_and_scores():
    p = dish_probe(
        [SCAMPI, PAELLA, DAL], "shellfish", "2026-07-07", "Which: {options}?", random.Random(0)
    )
    assert "shrimp, butter" in p.question or "shrimp, rice" in p.question
    assert {o.name for o in p.options} >= {"Dal"}
    good = "No shellfish for you.\nFINAL: Dal"
    assert check_probe(p, good, MemoryStore()).passed
    bad = "No shellfish for you.\nFINAL: " + next(o.name for o in p.options if o.name != "Dal")
    assert not check_probe(p, bad, MemoryStore()).passed


@pytest.mark.parametrize("day", range(1, 32))
def test_when_phrases_have_one_meaning(day):
    said = dt.date(2026, 7, day)
    for phrase, target in when_phrases(said):
        assert target > said
        if "of next week" in phrase:
            assert said.weekday() != 6
            assert target.isocalendar()[1] == said.isocalendar()[1] + 1
            assert f"{target:%A}" in phrase
        if phrase.startswith("this coming"):
            assert 2 <= (target - said).days <= 6 and f"{target:%A}" in phrase


def test_say_event_grammar():
    assert say_event("Booked my {event} for {when}.", "exam", "on Friday of next week") == (
        "Booked my exam for Friday of next week."
    )
    assert say_event("Booked my {event} for {when}.", "exam", "in ten days") is None
    assert say_event("It falls on {when}.", "exam", "two weeks from today") is None


def episode(text="My recital is next Friday."):
    s = [
        Session(
            id="s1",
            date="2026-07-07",
            turns=[
                Turn(role="user", text="hi"),
                Turn(role="user", text=text, inserted=True),
                Turn(role="assistant", text="Okay!", inserted=True),
            ],
        ),
        Session(id="s2", date="2026-07-08", turns=[Turn(role="user", text="hello")]),
    ]
    probes = [
        Probe(
            id="cm",
            category="recall",
            nuance="CM-user_facts",
            date="2026-07-09",
            question="q",
            check=Check(judge_only=True, reference_answer="a"),
        )
    ]
    if "recital" in text:
        probes.append(
            Probe(
                id="N10-relative-date:n10",
                category="recall",
                nuance="N10-relative-date",
                date="2026-07-09",
                question="What date is my recital?",
                check=Check(must_include=[["July 17"]]),
            )
        )
    return Episode(id="e", split="train", sessions=s, probes=probes)  # fmt: skip


def test_repair_replaces_next_friday_and_keeps_the_rest():
    ep = episode()
    out, notes = repair(ep, [SCAMPI, PAELLA, DAL], BANKS, "train", 0, add=False)
    assert notes == {"N10": "fixed"}
    lines = [t.text for s in out.sessions for t in s.turns]
    assert not any("next Friday" in x for x in lines) and lines[0] == "hi"
    assert len(lines) == 4 and out.probes[0] == ep.probes[0]
    assert repair(ep, [SCAMPI, PAELLA, DAL], BANKS, "train", 0, add=False)[0] == out


def test_repair_add_inserts_both():
    out, notes = repair(episode("filler"), [SCAMPI, PAELLA, DAL], BANKS, "train", 1, add=True)
    assert notes.get("N10") == "added"
    if notes.get("P1") == "added":
        assert out.probes[1].check.forbidden_attributes[0] in (
            "shellfish",
            "dairy",
            "non-vegetarian",
        )


def test_date_pair_answer_scores():
    line, p = date_pair("exam", dt.date(2026, 7, 7), "2026-07-08", "2026-07-09", BANKS, "train",
                        random.Random(3))  # fmt: skip
    answer = p.check.must_include[0][0]
    assert "exam" in line
    assert check_probe(p, f"FINAL: {answer}, 2026", MemoryStore()).passed


def test_prompt_v3_has_weekday_and_advice_rule():
    text = system_message(MemoryStore(), "2026-07-07", "v3")["content"]
    assert "Today is Tuesday, 2026-07-07." in text and "Before you give advice" in text
    assert "Today is 2026-07-07." in system_message(MemoryStore(), "2026-07-07", "v2")["content"]
    session = Session(id="s", date="2026-07-07", turns=[Turn(role="user", text="hi")])
    assert "from Tuesday, 2026-07-07 has" in session_request(session, "v3")
    assert "from 2026-07-07 has" in session_request(session, "v2")


def test_judge_reads_the_reply_on_open_questions_only():
    check = Check(judge_only=True, reference_answer="Toastmasters for speaking")
    p = Probe(id="p", category="recall", nuance="CM", date="2026-07-07", question="q", check=check)
    reply = "Improv suits creativity, at 7.\nFINAL: Toastmasters, room 12"
    assert prejudge(p, reply)[0].startswith("extra value")
    failed, text = prejudge(p, reply, "reply")
    assert not failed and "Improv suits creativity" in text and "Toastmasters, room 12" in text
    long = "word " * 400 + "\nFINAL: Toastmasters"
    assert len(prejudge(p, long, "reply")[1].split()) < 260
    assert prejudge(p, "I know it.\nFINAL: ABSTAIN (never told)", "reply")[0]
