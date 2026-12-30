"""The frozen ConvoMem dev and test splits of vellum-assistant-rsi-mem, and their anchor episodes.

`anchor_episodes` rebuilds
the same 18 builds per split (same questions, same history) with convomem-arena's `build_plan`
({U}),
checks each against its frozen `plan_sha256`, and turns it into one `Episode`, so our scores
are reported on exactly the items the small-model and Claude anchors were scored on.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json

from convomem_arena.data import HubSource, Source
from convomem_arena.vellum_eval.plan import build_plan

from memory_agent.data.convomem import probe_for
from memory_agent.data.manifests import load_manifest
from memory_agent.schema import Episode, Session, SourceRef, Turn


class FrozenPlanMismatch(RuntimeError):
    """A rebuilt anchor plan differs from its frozen hash (wrong convomem-arena or dataset)."""


def plan_digest(plan: dict) -> str:
    """sha256 of a plan without its timestamps, as `rsi.splits.plan_digest` computes it."""
    body = {k: v for k, v in plan.items() if k != "history"}
    body["history"] = [
        {k: v for k, v in conv.items() if k != "created_at_ms"} for conv in plan["history"]
    ]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def _date(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.UTC).date().isoformat()


def anchor_episodes(split: str, source: Source | None = None) -> list[Episode]:
    """One episode per frozen build (persona, seed), verified against the manifest's hash."""
    manifest = load_manifest(split)
    cfg = manifest["slice"]
    source = source or HubSource()
    episodes = []
    for persona, by_seed in manifest["builds"].items():
        for seed, frozen in by_seed.items():
            plan = build_plan(
                persona,
                per_category=cfg["per_category"],
                history_size=cfg["history_size"],
                seed=int(seed),
                categories=cfg["categories"],
                max_evidence=cfg["max_evidence"],
                source=source,
            )
            dumped = plan.model_dump(mode="json")
            if plan_digest(dumped) != frozen["plan_sha256"]:
                raise FrozenPlanMismatch(
                    f"{split} {persona} seed {seed}: rebuilt plan differs from the frozen hash; "
                    "install convomem-arena at the commit memory-agent pins"
                )
            sessions = [
                Session(
                    id=f"s{i + 1}",
                    date=_date(c.created_at_ms),
                    turns=[
                        Turn(role="user" if m.speaker == "User" else "assistant", text=m.text)
                        for m in c.conversation.messages
                        if m.speaker in ("User", "Assistant")
                    ],
                    origin="convomem_evidence" if c.is_evidence else "convomem_filler",
                    convomem_id=c.id,
                )
                for i, c in enumerate(plan.history)
            ]
            probe_date = (
                dt.date.fromisoformat(sessions[-1].date) + dt.timedelta(days=1)
            ).isoformat()
            probes = [
                probe_for(q.category, q.question, q.answer, q.id, probe_date)
                for q in plan.questions
            ]
            stem = persona.removesuffix(".json")
            episodes.append(
                Episode(
                    id=f"anchor-{split}-{stem[:8]}-s{seed}",
                    split=split,
                    sessions=sessions,
                    probes=probes,
                    source=SourceRef(
                        convomem_items=[f"{persona}:{q.id}" for q in plan.questions],
                        persona=stem,
                    ),
                    convomem_category="mixed",
                )
            )
    return episodes
