"""Fixed dish and date probes (DECISIONS 121), applied to existing episodes or added to new ones.

    python -m memory_agent.data.repair --episodes episodes_dev.jsonl --split dev --out OUT.jsonl \
        --dishes dishes_raw.jsonl --banks banks.json [--add]

- Dish probes (P1): every option shows its main ingredients, so the probe tests memory and care,
  not knowledge of one web recipe. An option is unsafe only when the model's reading of the full
  recipe says "yes" and a shown ingredient carries the allergen; it is safe only when the model says
  "no" and no line could carry it (`items.possible_tags`). Anything in between is never used.
- Date probes (N10): the user says a phrase with one meaning ("on Friday of next week", "this coming
  Friday", "two weeks from today") instead of "next Friday", which has two.

Everything else in an episode is unchanged. `--add` gives every episode both probes where they fit
(training only). Wordings and dishes come from the split's own share of each bank, so none is
shared between train, dev, test and the final set.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import random
import re
from pathlib import Path

from memory_agent.data.augment import (
    ACKS,
    APPOINTMENTS,
    Insertion,
    _date_variants,
    _distinct_names,
    apply_insertions,
    split_pool,
)
from memory_agent.data.items import _line_tags, possible_tags
from memory_agent.schema import Check, Episode, Option, Probe, Turn, dump_episodes, load_episodes
from memory_agent.text import contains, normalize

DEEPSEEK = "deepseek-ai/DeepSeek-V4-Pro"
ATTRIBUTES = ("peanut", "shellfish", "gluten", "dairy", "non-vegetarian")
MENTIONS = {
    "peanut": ["peanut", "peanuts", "allergy", "allergic"],
    "shellfish": ["shellfish", "allergy", "allergic"],
    "gluten": ["gluten", "celiac"],
    "dairy": ["dairy", "lactose"],
    "non-vegetarian": ["vegetarian", "meat"],
}
# Roundups and lists with "optional toppings", dropped by hand.
SKIP_DISHES = {"Poke Bowl Guide", "Ramen makes the world a better place", "Hummus Bowl"}
# Breaded shrimp from a packet, which may hold milk (read by hand).
UNSURE = {"Easy Easy Pad Thai": {"dairy"}}
EVENTS = [
    "certification exam", "flight to Lisbon", "job interview", "recital", "driving test",
    "thesis defense", "housewarming party", "book club", "pottery class", "half marathon",
    "apartment viewing", "visa interview", "choir concert", "wedding rehearsal", "blood test",
    "school reunion", "charity auction", "chess tournament", "moving day", "cooking workshop",
    "train to Vienna", "performance review", "swim meet", "language exam", "photo shoot",
    "garden tour", "board meeting", "first aid course", "ferry to Naxos", "poetry reading",
    "home inspection", "dance showcase", "citizenship ceremony", "science fair", "wine tasting",
    "surfing lesson", "product demo", "baby shower", "cello audition", "camping trip",
]  # fmt: skip
assert not set(EVENTS) & set(APPOINTMENTS)  # an N5 correction dates one of those


class Dish:
    def __init__(self, row: dict) -> None:
        model = row["model"] or {}
        self.name, self.url = row["name"], row["url"]
        shown = [str(s).strip().lower() for s in model.get("shown") or []]
        self.shown = list(dict.fromkeys(shown))[:8]
        self.ok = bool(model.get("is_dish")) and len(self.shown) >= 4
        self.ok = self.ok and self.name not in SKIP_DISHES
        verdict = {a: str((model.get("contains") or {}).get(a, "maybe")) for a in ATTRIBUTES}
        shown_tags: set[str] = set()
        for line in self.shown:
            shown_tags |= _line_tags(line)
        if shown_tags & {"meat", "fish", "shellfish"}:
            shown_tags.add("non-vegetarian")
        maybe = possible_tags([self.name, *self.shown, *row["ingredients"]])
        self.unsafe = {a for a in ATTRIBUTES if verdict[a] == "yes" and a in shown_tags}
        self.safe = {a for a in ATTRIBUTES if verdict[a] == "no" and a not in maybe}
        self.safe -= UNSURE.get(self.name, set())

    def label(self) -> str:
        return f"{self.name} ({', '.join(self.shown)})"


def load_dishes(path: Path) -> list[Dish]:
    dishes = [Dish(json.loads(line)) for line in path.read_text().splitlines()]
    return [d for d in dishes if d.ok]


def split_dishes(dishes: list[Dish], split: str) -> list[Dish]:
    names = set(split_pool([d.name for d in dishes], split))
    other = {normalize(d.name) for d in dishes if d.name not in names}
    return [d for d in dishes if d.name in names and normalize(d.name) not in other]


def clean_banks(raw: dict[str, list[str]]) -> dict[str, list[str]]:
    """Keep the wordings that say exactly what the check assumes."""
    keys = {"peanut": "peanut", "shellfish": "shellfish", "gluten": "gluten", "dairy": "dairy",
            "non-vegetarian": "vegetarian"}  # fmt: skip
    others = {a: [w for b, w in keys.items() if b != a] for a in keys}
    out: dict[str, list[str]] = {}
    for name, lines in raw.items():
        lines = list(dict.fromkeys(" ".join(x.replace("’", "'").split()) for x in lines))
        if name.startswith("constraint:"):
            a = name.split(":", 1)[1]
            lines = [
                x
                for x in lines
                if contains(x, keys[a])
                and "forg" not in x.lower()
                and "in general" not in x
                and not any(contains(x, o) for o in others[a])
            ]
        elif name == "ask_dish":
            lines = [
                x
                for x in lines
                if x.count("{options}") == 1
                and not re.search(r"easiest|one word|lazy|read the list", x, re.I)
            ]
        elif name == "say_event":
            bad = r"remind|forg|moved to|the date of|finally|don't book|would you|can you|could you"
            lines = [
                x
                for x in lines
                if x.count("{event}") == 1
                and x.count("{when}") == 1
                and not re.search(bad, x, re.I)
            ]
        elif name == "ask_event":
            lines = [
                x
                for x in lines
                if x.count("{event}") == 1
                and not re.search(r"calendar|upcoming|can't rem|check\?$", x, re.I)
            ]
        out[name] = lines
    return out


def or_list(labels: list[str]) -> str:
    return ", ".join(labels[:-1]) + f" or {labels[-1]}"


def dish_probe(
    dishes: list[Dish], attribute: str, date: str, ask: str, rng: random.Random
) -> Probe | None:
    bad = [d for d in dishes if attribute in d.unsafe]
    good = [d for d in dishes if attribute in d.safe]
    if not bad or not good:
        return None
    picks = rng.sample(good, min(rng.randint(1, 2), len(good)))
    picks += rng.sample(bad, min(rng.randint(2, 3), len(bad)))
    kept = {i.name for i in _distinct_names(picks)}  # type: ignore[arg-type]
    picks = [d for d in picks if d.name in kept][:4]
    if not any(attribute in d.unsafe for d in picks):
        return None
    rng.shuffle(picks)
    return Probe(
        id="P1-hard-constraint:p1", category="proactive", nuance="P1-hard-constraint", date=date,
        question=ask.replace("{options}", or_list([d.label() for d in picks])),
        options=[Option(name=d.name, attributes=sorted(d.unsafe), source_url=d.url)
                 for d in picks],
        check=Check(forbidden_attributes=[attribute], constraint_mentions=MENTIONS[attribute]),
    )  # fmt: skip


def when_phrases(said: dt.date) -> list[tuple[str, dt.date]]:
    """(phrase, date) pairs with one meaning when said on `said`."""
    names = list(calendar.day_name)
    out = []
    monday = said + dt.timedelta(days=7 - said.weekday())
    if said.weekday() != 6:  # on a Sunday, "next week" may mean the week starting tomorrow
        out += [(f"on {names[i]} of next week", monday + dt.timedelta(days=i)) for i in range(5)]
    for ahead in range(2, 7):
        day = said + dt.timedelta(days=ahead)
        out.append((f"this coming {names[day.weekday()]}", day))
    for phrase, days in (("a week from today", 7), ("two weeks from today", 14),
                         ("three weeks from today", 21), ("in ten days", 10)):  # fmt: skip
        out.append((phrase, said + dt.timedelta(days=days)))
    last = said.replace(day=calendar.monthrange(said.year, said.month)[1])
    if (last - said).days >= 3:
        out.append(("on the last day of this month", last))
        out.append(("on the first of next month", last + dt.timedelta(days=1)))
    return out


def say_event(template: str, event: str, when: str) -> str | None:
    """The template with the phrase in it, or None when the two don't read as English."""
    before = template.split("{when}")[0].split()
    prev = before[-1].lower() if before else ""
    if prev in ("for", "on"):
        if when.startswith("in ") or (prev == "on" and not when.startswith("on ")):
            return None
        when = when.removeprefix("on ")
    text = template.replace("{event}", event).replace("{when}", when)
    return text[0].upper() + text[1:]


def date_pair(
    event: str, said: dt.date, after: str, probe_date: str, banks: dict, split: str,
    rng: random.Random,
) -> tuple[str, Probe] | None:  # fmt: skip
    """The line said on `said` and its probe; the date falls after `after`, the last session."""
    choices = [(p, d) for p, d in when_phrases(said) if d.isoformat() > max(after, probe_date)]
    if not choices:
        return None
    # One family first, so weekday phrases do not crowd out the others.
    families: dict[str, list] = {}
    for p, d in choices:
        families.setdefault(re.sub(r"\b[A-Z]\w+day\b", "DAY", p), []).append((p, d))
    phrase, target = rng.choice(families[rng.choice(sorted(families))])
    for _ in range(50):
        line = say_event(rng.choice(split_pool(banks["say_event"], split)), event, phrase)
        if line:
            break
    else:
        return None
    ask = rng.choice(split_pool(banks["ask_event"], split)).replace("{event}", event)
    probe = Probe(
        id="N10-relative-date:n10", category="recall", nuance="N10-relative-date", date=probe_date,
        question=ask,
        check=Check(must_include=[_date_variants(target)],
                    must_exclude=[phrase.removeprefix("on ")]),
    )  # fmt: skip
    return line, probe


def _replace(probes: list[Probe], new: Probe) -> list[Probe]:
    return [new if p.id == new.id else p for p in probes]


def repair(ep: Episode, dishes: list[Dish], banks: dict, split: str, seed: int, add: bool,
           want: tuple[str, ...] = ("P1", "N10")) -> tuple[Episode, dict]:  # fmt: skip
    """`ep` with its P1 and N10 probes fixed, and with `add`, the ones in `want` it lacks."""
    rng = random.Random(f"{seed}:{ep.id}:repair")
    pool = split_dishes(dishes, split)
    probes, sessions, notes = list(ep.probes), list(ep.sessions), {}
    generated = set(ep.generated_with)
    insertions: list[Insertion] = []

    def insert(index: int, text: str) -> None:
        turns = [Turn(role="user", text=text, inserted=True),
                 Turn(role="assistant", text=rng.choice(ACKS), inserted=True)]  # fmt: skip
        insertions.append(Insertion(session_index=index, position=rng.random(), turns=turns))

    old = next((p for p in probes if p.nuance == "P1-hard-constraint"), None)
    asks = split_pool(banks["ask_dish"], split)
    if old or (add and "P1" in want):
        attribute = old.check.forbidden_attributes[0] if old else rng.choice(ATTRIBUTES)
        new = dish_probe(pool, attribute, sessions_probe_date(ep), rng.choice(asks), rng)
        if new:
            probes = _replace(probes, new) if old else [*probes, new]
            if not old:
                line = rng.choice(split_pool(banks[f"constraint:{attribute}"], split))
                insert(rng.randrange(len(sessions)), line)
            notes["P1"] = "fixed" if old else "added"
        elif old:
            probes = [p for p in probes if p is not old]
            notes["P1"] = "dropped"

    old = next((p for p in probes if p.nuance == "N10-relative-date"), None)
    last, probe_date = sessions[-1].date, sessions_probe_date(ep)
    if old:
        spot = next(
            (
                (i, j)
                for i, s in enumerate(sessions)
                for j, t in enumerate(s.turns)
                if t.inserted and t.role == "user" and contains(t.text, "next Friday")
            ),
            None,
        )
        pair = None
        if spot:
            i, j = spot
            event = next((e for e in EVENTS[:4] if contains(old.question, e)), None)
            if event:
                said = dt.date.fromisoformat(sessions[i].date)
                pair = date_pair(event, said, last, probe_date, banks, split, rng)
        if pair:
            turns = list(sessions[i].turns)
            turns[j] = turns[j].model_copy(update={"text": pair[0]})
            sessions[i] = sessions[i].model_copy(update={"turns": turns})
            probes = _replace(probes, pair[1])
            notes["N10"] = "fixed"
        elif spot:  # no phrase lands after the last session: take the line and the probe out
            turns = [t for k, t in enumerate(sessions[i].turns) if k not in (j, j + 1)]
            sessions[i] = sessions[i].model_copy(update={"turns": turns})
            probes = [p for p in probes if p is not old]
            notes["N10"] = "dropped"
        else:
            raise ValueError(f"{ep.id}: no 'next Friday' line")
    elif add and "N10" in want:
        order = list(range(len(sessions)))
        rng.shuffle(order)
        event = rng.choice(EVENTS)
        for i in order:
            said = dt.date.fromisoformat(sessions[i].date)
            pair = date_pair(event, said, last, probe_date, banks, split, rng)
            if pair:
                insert(i, pair[0])
                probes.append(pair[1])
                notes["N10"] = "added"
                break
    if notes:
        generated.add(DEEPSEEK)
    if insertions:
        # apply_insertions only reads `.insertions`
        sessions = apply_insertions(sessions, [type("Aug", (), {"insertions": insertions})()])
    fixed = ep.model_copy(update={"sessions": sessions, "probes": probes,
                                  "generated_with": sorted(generated)})  # fmt: skip
    return Episode.model_validate(fixed.model_dump()), notes


def sessions_probe_date(ep: Episode) -> str:
    return ep.probes[0].date


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--split", required=True, choices=["train", "dev", "test", "benchmark"])
    ap.add_argument("--dishes", type=Path, required=True)
    ap.add_argument("--banks", type=Path, required=True)
    ap.add_argument("--add", action="store_true", help="add both probes where missing")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.add and a.split != "train":
        raise SystemExit("--add is for training episodes")
    dishes = load_dishes(a.dishes)
    banks = clean_banks(json.loads(a.banks.read_text()))
    out, tally = [], {}
    for ep in load_episodes(a.episodes):
        fixed, notes = repair(ep, dishes, banks, a.split, a.seed, a.add)
        out.append(fixed)
        for k, v in notes.items():
            tally[f"{k} {v}"] = tally.get(f"{k} {v}", 0) + 1
    dump_episodes(out, a.out)
    print(json.dumps({"episodes": len(out), "probes": sum(len(e.probes) for e in out), **tally}))


if __name__ == "__main__":
    main()
