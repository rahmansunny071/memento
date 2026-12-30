"""ConvoMem access for the data lane: item ids, the three-way persona split, and episode building.

Reads ConvoMem through convomem-arena's loader (`convomem_arena.data`, used read-only;
https://github.com/rahmansunny071/convomem-arena). Nothing here writes ConvoMem text to disk:
selection keeps ids only, and `build_episode` joins ids back to the text at use time.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from convomem_arena.data import (
    CATEGORIES,
    EVIDENCE_ROOT,
    FILLER_ROOT,
    Conversation,
    EvidenceItem,
    HubSource,
    Source,
    parse_evidence_file,
    parse_filler_file,
    persona_split,
)

from memory_agent.data.manifests import frozen_personas
from memory_agent.schema import Check, Probe, Session, Turn

SHORT_ANSWER_WORDS = 3  # a gold answer this short is matched by code; longer ones need a key span


@dataclass(frozen=True)
class ItemRef:
    """One ConvoMem evidence item: `<category>/<n>_evidence/<persona_file>#<index>`."""

    category: str
    evidence_count: int
    persona_file: str
    index: int

    @property
    def id(self) -> str:
        return f"{self.category}/{self.evidence_count}_evidence/{self.persona_file}#{self.index}"

    @classmethod
    def parse(cls, item_id: str) -> ItemRef:
        path, index = item_id.rsplit("#", 1)
        category, folder, persona_file = path.split("/", 2)
        return cls(category, int(folder.split("_", 1)[0]), persona_file, int(index))

    @classmethod
    def of(cls, item: EvidenceItem) -> ItemRef:
        return cls(item.category, item.evidence_count, item.persona_file, item.item_index)


def persona_name(persona_file: str) -> str:
    return persona_file.removesuffix(".json")


def assign_split(persona_file: str, seed: int) -> str:
    """The split of a persona, the same in every process.

    - The frozen dev and test personas of the Vellum-RSI evals (`manifests`) are always in our
      `dev` and `test`, so those anchor scores stay comparable.
    - Every other convomem-arena `dev` persona (`persona_split`) is `train`.
    - Every other convomem-arena `test` persona is halved by a seeded hash into `test` and the
      held-out `benchmark` slice; none ever reaches training, and `plan_split` does not select
      from it.
    """
    if persona_file in frozen_personas("dev"):
        return "dev"
    if persona_file in frozen_personas("test"):
        return "test"
    if persona_split(persona_file) == "dev":
        return "train"
    digest = hashlib.sha256(f"{seed}:{persona_name(persona_file)}".encode()).digest()
    return "test" if int.from_bytes(digest[:8], "big") / 2**64 < 0.5 else "benchmark"


class ConvoMemReader:
    """Item and filler lookups over a convomem-arena `Source` (Hub by default, cached)."""

    def __init__(self, source: Source | None = None) -> None:
        self.source = source or HubSource()
        self._file = lru_cache(maxsize=64)(self._read_items)
        self.filler = lru_cache(maxsize=64)(self._read_filler)

    def folder(self, category: str, evidence_count: int) -> str:
        return f"{EVIDENCE_ROOT}/{CATEGORIES[category][0]}/{evidence_count}_evidence"

    def persona_files(self, category: str, evidence_count: int) -> list[str]:
        return self.source.list_files(self.folder(category, evidence_count))

    def items(self, category: str, evidence_count: int, persona_file: str) -> list[EvidenceItem]:
        return self._file(category, evidence_count, persona_file)

    def iter_items(self, category: str) -> Iterator[EvidenceItem]:
        for n in CATEGORIES[category][1]:
            for persona_file in self.persona_files(category, n):
                yield from self.items(category, n, persona_file)

    def item(self, ref: ItemRef) -> EvidenceItem:
        for item in self.items(ref.category, ref.evidence_count, ref.persona_file):
            if item.item_index == ref.index:
                return item
        raise KeyError(f"no ConvoMem item {ref.id}")

    def filler_by_id(self, persona_file: str) -> dict[str, Conversation]:
        return {c.id: c for c in self.filler(persona_file)}

    def _read_items(self, category: str, n: int, persona_file: str) -> list[EvidenceItem]:
        payload = self.source.read_json(f"{self.folder(category, n)}/{persona_file}")
        return parse_evidence_file(payload, category, n, persona_file)

    def _read_filler(self, persona_file: str) -> list[Conversation]:
        return parse_filler_file(self.source.read_json(f"{FILLER_ROOT}/{persona_file}"))


def to_session(
    conversation: Conversation, session_id: str, date: str, origin: str, max_messages: int | None
) -> Session:
    messages = conversation.messages[:max_messages] if max_messages else conversation.messages
    turns = [
        Turn(role="user" if m.speaker == "User" else "assistant", text=m.text)
        for m in messages
        if m.speaker in ("User", "Assistant")
    ]
    return Session(
        id=session_id, date=date, turns=turns, origin=origin, convomem_id=conversation.id
    )


def convomem_probe(item: EvidenceItem, probe_id: str, date: str) -> Probe:
    """The item's own question as a probe."""
    return probe_for(item.category, item.question, item.answer, probe_id, date)


def probe_for(category: str, question: str, answer: str, probe_id: str, date: str) -> Probe:
    """A ConvoMem question as a probe, checked by code where ConvoMem's gold allows it."""
    answer = answer.strip()
    if category == "abstention":
        return Probe(
            id=probe_id,
            category="abstain",
            nuance="CM-abstention",
            date=date,
            question=question,
            check=Check(abstain="never_said", reference_answer=answer),
        )
    probe_category = {
        "user_facts": "recall",
        "assistant_facts": "recall",
        "changing_facts": "update",
        "preferences": "proactive",
        "implicit_connections": "recall",
    }[category]
    short = len(answer.split()) <= SHORT_ANSWER_WORDS and category in (
        "user_facts",
        "assistant_facts",
        "changing_facts",
    )
    check = (
        Check(must_include=[[answer.rstrip(".")]], reference_answer=answer)
        if short
        else Check(judge_only=True, reference_answer=answer)
    )
    return Probe(
        id=probe_id,
        category=probe_category,
        nuance=f"CM-{category}",
        date=date,
        question=question,
        check=check,
    )
