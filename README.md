# Memento

Memento is a small assistant model that keeps a long-term memory of its user across many chats. It manages that memory itself through five tools: `memory_save`, `memory_update`, `memory_forget`, `memory_search` and `profile_write`.

This repo holds what carries over from one Memento release to the next: the memory tools, the training data generation, the reward and scoring code, the evals, and the training recipe for each released version. Training runs with [Halo](https://github.com/whitecircle/halo) on Hugging Face Jobs or Modal.

## Releases

| Release | Model | Training data | Evaluation data | Recipe |
| --- | --- | --- | --- | --- |
| Memento | [Qwen3-4B-Memento](https://huggingface.co/Sajjadur/Qwen3-4B-Memento) | [memento-train](https://huggingface.co/datasets/Sajjadur/memento-train) | [convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops) | [recipes/memento](recipes/memento/README.md) |
| Memento v2 | [Qwen3-4B-Memento-v2](https://huggingface.co/Sajjadur/Qwen3-4B-Memento-v2) | [memento-train-v2](https://huggingface.co/datasets/Sajjadur/memento-train-v2) | [memento-dev-v2](https://huggingface.co/datasets/Sajjadur/memento-dev-v2), [memento-test-v2](https://huggingface.co/datasets/Sajjadur/memento-test-v2) (gated) | [recipes/memento-v2](recipes/memento-v2/README.md) |

New versions are tried in a private testbed first. How a version gets here, and how to train the recipe on another base model, is in [recipes/README.md](recipes/README.md).

## Layout

| Path | What it holds |
| --- | --- |
| `memory_agent/` | The memory tools and store, the search (`lookup.py`), the conversation loop and system prompts (`episode.py`), probe scoring (`scoring.py`), the LLM judge (`judge.py`) and the Halo RL environment (`halo_env.py`) |
| `memory_agent/data/` | Episode building: ConvoMem conversations, loaded and split with [convomem-arena](https://github.com/rahmansunny071/convomem-arena), plus inserted facts and probes, deduplication, wording |
| `memory_agent/external/` | LoCoMo and LongMemEval, including their forgetting variants |
| `teacher.py`, `sft_clean.py`, `sft/` | SFT data generation: a teacher model runs the episodes, then rows are cleaned, filtered and assembled |
| `grpo/` | GRPO on the memory environment (`train_memory_grpo.py`) and the RL pool builder |
| `sft/*.yaml`, `grpo/*.yaml` | Halo training configs. Each release's recipe names the ones it uses |
| `eval.py`, `rejudge.py`, `diagnose.py`, `lookup_bench.py` | MemScore evaluation, re-judging saved runs, failure diagnosis, and an offline search benchmark |
| `guardrails/` | Contamination and data-quality audits, IFEval, and the general-skills regression suite |
| `hfjobs/`, `modal/` | Launchers for Hugging Face Jobs and Modal, with spend caps (`budget.py`) |
| `splits/`, `fixtures/` | The frozen ConvoMem dev and test split manifests behind Memento's evaluation data, built with [convomem-arena](https://github.com/rahmansunny071/convomem-arena) 0.1.4, and synthetic test fixtures |
| `docs/` | The decision and failure logs for both releases, how to read them, and the [lessons learned](docs/lessons-learned/memento.md) |

## Setup

```bash
uv sync --extra dev --extra data --extra lookup
uv run --extra dev --extra data --extra lookup pytest -q
```

The `data` extra installs [convomem-arena](https://github.com/rahmansunny071/convomem-arena) from GitHub, pinned to commit `4c40c89`, and `lookup` installs the embedder the search uses.

## Things to know

- **The judge runs on OpenRouter.** It is the only piece outside Hugging Face, Halo and Modal. It grades open questions in the evals and in the RL reward, and both published scores used it. It reads `OPENROUTER_API_KEY`.
- **Teacher models** are called through any OpenAI-compatible endpoint. Memento v2's data came from DeepSeek-V4-Pro through Hugging Face Inference Providers.
- **No data is committed.** Configs read their data from the bucket or volume the launchers mount at `/mnt/halo/data`. The released data is on the Hugging Face pages above.
- **The gated test conversations are not here,** and neither is the code that built them. Request access on the test set's page.
- **Comments cite DECISIONS and WHAT_BROKE entries.** Both logs are in [docs/](docs/): every choice with its options, reasons and cost, and every failure with its cause, fix and lesson, from the first Memento through v2.

## License

- **Memento's own code, configs and docs** are under the [Apache License 2.0](LICENSE).
- **`splits/`** lists ConvoMem conversation and question ids. Those ids come from [ConvoMem](https://huggingface.co/datasets/Salesforce/ConvoMem), so the split files follow its [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license. The data the builders produce from ConvoMem is under the same terms.
- **[Halo](https://github.com/whitecircle/halo)** is a dependency, not part of this repo. Training runs install it and use it under its own Halo License: Apache 2.0 with supplemental terms. The few NCCL shim lines in `modal/train.py` follow Halo's `Dockerfile.vllm` and stay under the Halo License.
- **[convomem-arena](https://github.com/rahmansunny071/convomem-arena)** is a dependency under the MIT License.

## Credits

- **[ConvoMem](https://huggingface.co/datasets/Salesforce/ConvoMem)** by Salesforce AI Research ([paper](https://arxiv.org/abs/2511.10523)) supplies the conversations, personas and questions that every Memento episode is built on.
- **[convomem-arena](https://github.com/rahmansunny071/convomem-arena)** (MIT) is the loader and split code used to read ConvoMem: `memory_agent/data/convomem.py` and `select.py` load, split and mix its conversations, and `memory_agent/data/frozen.py` rebuilds the frozen dev and test episodes with its plan builder.
- **[Halo](https://github.com/whitecircle/halo)** trains every recipe.
