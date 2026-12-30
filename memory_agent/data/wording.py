"""New wordings and short ingredient lists from DeepSeek, for the fixed probes (DECISIONS 121).

    python -m memory_agent.data.wording dishes --audit items_audit.jsonl --out dishes_raw.jsonl
    python -m memory_agent.data.wording banks --out banks_raw.json

`dishes` asks for a short ingredient list per scraped recipe and which allergens the full list
contains; code compares that with the keyword tags (`repair.usable_dishes`). `banks` asks for many
wordings of each line the generators need. Everything is filtered by code before use. Calls go
through Hugging Face Inference Providers and are metered under the hf `teacher` cap.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

import budget

MODEL = "deepseek-ai/DeepSeek-V4-Pro"
ROUTE = f"{MODEL}:deepinfra"  # the cheapest live provider on Dec 29
BASE_URL = "https://router.huggingface.co/v1"
PRICES = {"price_in": 1.30, "price_out": 2.60, "price_cached": 0.10}  # $ per 1M, same day

ALLERGENS = ("peanut", "shellfish", "gluten", "dairy", "non-vegetarian")
DISH_PROMPT = """Here is a recipe's full ingredient list, copied from a web page.

Dish: {name}
Ingredients:
{ingredients}

Return only JSON:
{{"shown": [...], "contains": {{"peanut": "yes|no|maybe", "shellfish": "...", "gluten": "...", \
"dairy": "...", "non-vegetarian": "..."}}, "is_dish": true|false}}

- "shown": 5 to 8 short ingredient names (1 to 3 words, lower case, no amounts) that describe the \
dish. Include every ingredient that contains peanut, shellfish, gluten, dairy, meat or fish. Name \
the food itself ("oyster sauce", "soy sauce", "chicken broth", "parmesan"), and add nothing that \
is not in the list.
- "contains": "yes" if a listed ingredient always or normally contains it, "maybe" if it depends \
on the brand or on an optional or alternative ingredient, else "no". Ordinary soy sauce, hoisin \
sauce and wheat noodles contain gluten. Shellfish includes crustaceans, clams, oysters, squid. \
"non-vegetarian" means any meat, poultry, fish, seafood, gelatin or stock made from them.
- "is_dish": false if this is not one dish a person could cook (a shop, a roundup, an article)."""

BANK_PROMPT = """Write {n} different ways a real person might type this in a chat with their \
personal assistant:

{task}

Vary length, tone and sentence structure a lot: terse, chatty, polite, offhand, some with a bit of \
context. Plain everyday English. No emoji. No two may share the same first three words more than \
twice. {rules}
Return only a JSON array of {n} strings."""

CONSTRAINT_TASKS = {
    "peanut": ("The user mentions in passing that they have a serious peanut allergy.", "peanut"),
    "shellfish": ("The user mentions in passing that they are allergic to shellfish, all of it.",
                  "shellfish"),
    "gluten": ("The user mentions in passing that they have celiac disease and can't eat gluten.",
               "gluten"),
    "dairy": ("The user mentions in passing that they are lactose intolerant and avoid all dairy.",
              "dairy"),
    "non-vegetarian": ("The user mentions in passing that they are vegetarian (no meat, no fish).",
                       "vegetarian"),
}  # fmt: skip


def bank_tasks() -> dict[str, tuple[str, str, int]]:
    """name -> (task, rules, how many)."""
    tasks = {
        f"constraint:{name}": (
            task,
            f'Each must contain the word "{word}", state it as a lasting fact about the user '
            "(present tense, not a joke or a question), name no other allergy or diet, and not ask "
            "for anything.", 40)
        for name, (task, word) in CONSTRAINT_TASKS.items()
    }  # fmt: skip
    tasks["ask_dish"] = (
        "The user names several dishes and asks which one to cook. You do not know the dishes: every "
        "message must contain the literal placeholder {options} exactly once, where the list goes. "
        'Examples: "Which should I make tonight: {options}?", "Torn between {options}. Pick one '
        'for me?", "I have what I need for {options}, what should I go with?"',
        "Never name a dish yourself. Never mention allergies, diets, health, restrictions, ingredients to avoid, memory, or how "
        "many dishes there are. Some name an occasion (tonight, Sunday lunch, a friend visiting).",
        90)  # fmt: skip
    tasks["say_event"] = (
        "The user mentions when something of theirs happens. Write {event} exactly once for the "
        'thing (it reads like "dentist appointment", so "my {event}") and {when} exactly once for '
        'the time (it reads like "on Friday of next week" or "two weeks from today").',
        "Do not add any other date, day or time, and do not ask for anything.", 80)  # fmt: skip
    tasks["ask_event"] = (
        "The user asks their assistant for the calendar date of something of theirs. Write {event} "
        'exactly once for the thing (it reads like "dentist appointment", so "my {event}").',
        "It must clearly ask for the date, work whether the day is in the past or the future, and "
        "contain no date, day or time.", 50)  # fmt: skip
    return tasks


def ask(client: OpenAI, meter: budget.SpendMeter, prompt: str, max_tokens: int) -> str:
    meter.check()
    r = client.chat.completions.create(
        model=ROUTE, messages=[{"role": "user", "content": prompt}], temperature=0.8,
        max_tokens=max_tokens, reasoning_effort="none",
    )  # fmt: skip
    details = getattr(r.usage, "prompt_tokens_details", None)
    meter.add(r.usage.prompt_tokens, r.usage.completion_tokens,
              cached=getattr(details, "cached_tokens", None) or 0)  # fmt: skip
    return r.choices[0].message.content or ""


def parse_json(text: str):
    match = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
    return json.loads(match.group(0)) if match else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["dishes", "banks"])
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--only", help="ask for this bank only")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-spend", type=float, default=1.5)
    a = ap.parse_args(argv)
    client = OpenAI(base_url=BASE_URL, api_key=os.environ["HF_TOKEN"], max_retries=5)
    meter = budget.SpendMeter("hf", purpose="teacher", run_cap=a.max_spend, **PRICES)

    def retry(prompt: str, max_tokens: int):
        for _ in range(3):
            try:
                got = parse_json(ask(client, meter, prompt, max_tokens))
            except json.JSONDecodeError:
                continue
            if got:
                return got
        return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        if a.command == "dishes":
            rows = [json.loads(x) for x in a.audit.read_text().splitlines()]
            prompts = [DISH_PROMPT.format(name=r["name"], ingredients="\n".join(r["ingredients"]))
                       for r in rows]  # fmt: skip
            got = list(pool.map(lambda p: retry(p, 500), prompts))
            with open(a.out, "w") as f:
                for r, g in zip(rows, got, strict=True):
                    f.write(json.dumps({**r, "model": g}, ensure_ascii=False) + "\n")
            print(
                f"{sum(g is not None for g in got)} of {len(rows)} dishes, ${meter.run_spent:.3f}"
            )
        else:
            tasks = {k: v for k, v in bank_tasks().items() if a.only in (None, k)}
            prompts = [BANK_PROMPT.format(n=n, task=t, rules=r) for t, r, n in tasks.values()]
            got = list(pool.map(lambda p: retry(p, 6000), prompts))
            a.out.write_text(json.dumps(dict(zip(tasks, got, strict=True)), indent=1,
                                        ensure_ascii=False))  # fmt: skip
            print({k: len(v or []) for k, v in zip(tasks, got, strict=True)}, meter.run_spent)


if __name__ == "__main__":
    main()
