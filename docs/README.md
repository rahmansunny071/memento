# Decision and failure logs

These are the working logs kept while the two Memento releases were built, from Dec 1 to Dec 30, 2026.
They are published as written at the time, with the costs, caps and mistakes left in.

- [DECISIONS.md](DECISIONS.md): every infrastructure and method choice, with its constraints, options, reasons and outcome.
- [WHAT_BROKE.md](WHAT_BROKE.md): every failure, gap and success worth repeating, with its cause, how it was caught, the fix, the cost and the lesson.
- [lessons-learned/memento.md](lessons-learned/memento.md): what both releases taught us about data generation, distillation, SFT and RL.

Comments in the code cite entries as `DECISIONS 78` or `WHAT_BROKE Evaluation 33` (section, then number).

## How to read them

- **"User"** is the maintainer. **"AI"** is the coding agent that wrote the code and kept these logs. Each entry says who decided.
- **Times are Pacific.** Costs are actual spend unless marked as an estimate.
- **Gaps in the numbering are expected.** Entries about the demo app, the on-device builds, two side studies (weight editing and interpretability) and the agents' own working setup were left out. Numbers were kept as they were, so the citations in the code still match.
- **Some files named in the logs are not here,** such as PLAN.md, LANES.md, RESOURCE_ALLOCATION.md and `reports/`. They stayed in the private working repo. `#NN` numbers are issues in its private tracker.
- **Bucket paths** are shown as `<bucket>`.
- **Entries numbered S…** (DECISIONS S91, WHAT_BROKE Training S44 and S45) come from the competition's submission branch, which numbered them in a range that clashes with the rest. They hold the first Memento's LongMemEval and LoCoMo scores.

## Internal names

| Name in the logs | What it is |
|---|---|
| SFT v1, SFT v2 | The first two supervised fine-tunes (Dec 4 and 5). Not released. |
| GRPO 150, RL-300, branches A and B | The first RL runs, from SFT v2. Not released. |
| SFT v3 | Released as [Qwen3-4B-Memento-SFT](https://huggingface.co/Sajjadur/Qwen3-4B-Memento-SFT). |
| RL v2 step 75, "memento" | Released as [Qwen3-4B-Memento](https://huggingface.co/Sajjadur/Qwen3-4B-Memento), the first release. Recipe: [recipes/memento](../recipes/memento/README.md). |
| SFT v4 | A fine-tune from Memento's own answers. Missed its gate, not released. |
| SFT v5 | Released as [Qwen3-4B-Memento-v2](https://huggingface.co/Sajjadur/Qwen3-4B-Memento-v2). Recipe: [recipes/memento-v2](../recipes/memento-v2/README.md). |
| RL v3 | 25 RL steps from SFT v5. No gain, not released. |
| lookup v1 (the original search), v2, v3 | Versions of `memory_search`. v2 is used by both releases. v3 (Dec 30) shows more notes and matches the key; it is in `memory_agent/lookup.py`. |
| lookup v3-memento, v3.1, v3.2 | Dec 12 experiments where the model ranks its own notes. None was adopted. |
| prompt v1, v2, v3 | Versions of the system prompt. Memento uses v2, Memento v2 uses v3. |
| memops-v0, v1.1 | Early builds of the episode data, published as [convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops). |
| dev-plus | The 360-conversation dev set, published as [memento-dev-v2](https://huggingface.co/datasets/Sajjadur/memento-dev-v2). |
| final set | The 300-conversation test set, published gated as [memento-test-v2](https://huggingface.co/datasets/Sajjadur/memento-test-v2). |
| L8 to L17 | Workstreams ("lanes"). L14 is the general-skills check (IFEval, GSM8K, MMLU, BFCL). L15 is SFT v3 and RL v2 on lookup v2. L10 and L11 are the side studies left out here. |
| P1, N2, N10, U1, CM-* | Probe types: a hard food constraint, a forget request, a relative date, a current value, and ConvoMem's own question categories. |
