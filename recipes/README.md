# Recipes

One folder per released version. Each README names the configs, data, settings and results of that release, and links its Hugging Face pages.

| Release | Starts from | Stages |
| --- | --- | --- |
| [memento](memento/README.md) | Qwen3-4B-Instruct-2507 | LoRA SFT, merged, then 75 steps of GRPO |
| [memento-v2](memento-v2/README.md) | Qwen3-4B-Memento | One LoRA SFT round, merged |

## Adding a release

A version moves here from the testbed when all of these hold:

1. **It beats the latest release on a fresh test set,** one that no training or tuning choice ever saw, scored once with the same harness for both models.
2. **Its Hugging Face pages are live:** the model, and its training and evaluation data.
3. **Its recipe is complete:** the configs, the data builder and the settings here match what its model card says.

Then add `recipes/<release>/README.md`, the configs it uses, a row in the root README's release table, and any code the recipe needs that is not here yet. Experiments that did not ship stay in the testbed; what they taught is in the logs under [docs/](../docs/).

## Training another base model

The recipe carries over to other models with one adapter per base model. What to change:

- **Base model and adapter:** `model_name_or_path`, and `lora_target_modules` if the model names its layers differently. Tune `lora_r`, `lora_alpha` and `learning_rate` for its size.
- **Chat template:** the SFT rows are stored as `messages` plus `tools`, and Halo renders them with the model's own chat template at training time, so the data needs no rewrite. Set `assistant_message_template` to the string that opens an assistant turn in that template, since it marks which tokens are trained.
- **Tool calls at serving time:** the launchers start vLLM with `--tool-call-parser hermes`, Qwen's format. Another model family needs its own parser there (`hfjobs/launch.py`, `modal/train.py`).
- **Halo support:** the model must be in Halo's compatibility matrix.
- **Data from a model's own mistakes:** Memento v2's data targets questions Memento got wrong. For a new base model, run `eval.py` on the train episodes first, then build the set from its own failures.
