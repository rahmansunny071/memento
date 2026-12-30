# Memento v2

[Qwen3-4B-Memento-v2](https://huggingface.co/Sajjadur/Qwen3-4B-Memento-v2): Memento after one more LoRA SFT round, merged into the weights.

## SFT

- **Config:** `sft/sft-memory-v5.yaml`
- **Data:** `train.jsonl` from [memento-train-v2](https://huggingface.co/datasets/Sajjadur/memento-train-v2), 2,214 rows. Most are DeepSeek-V4-Pro's passing answers to questions Memento got wrong. The rest are update, forgetting and general-skill rows carried over from Memento's training set. Memento's new answers are only used to find the questions it fails.
- **Builder:** `sft/v5/build.py`. It reads saved `eval.py` runs of Memento and DeepSeek on the train episodes, keeps DeepSeek's passing answers where Memento failed, adds the sessions those answers needed, balances "never told" answers against answered ones, and drops anything that overlaps the dev or test sets.
- **Settings:** starts from Qwen3-4B-Memento. LoRA rank 64, alpha 128, all attention and MLP projections, 3 epochs, learning rate 1e-4, cosine schedule, rows packed to 8,192 tokens. Prompt `v3`.

```bash
python hfjobs/launch.py sft --hours 2 --bucket hf://buckets/<you>/<bucket> \
    --config sft/sft-memory-v5.yaml --data hf://buckets/<you>/<bucket>/data/sft
```

Put the training file in the bucket as `data/sft/train-v5.jsonl` first.

## Results

On the 300 held-out conversations of [memento-test-v2](https://huggingface.co/datasets/Sajjadur/memento-test-v2), scored once, 3 runs at temperature 0, search `v2`, prompt `v3`:

| | Memento | Memento v2 |
| --- | ---: | ---: |
| MemScore | 81.1 | **88.3** |
| recall | 67.3 | 83.5 |
| update | 84.1 | 83.4 |
| forget | 83.2 | 92.2 |
| proactive | 78.0 | 90.6 |
| abstain | 92.9 | 91.5 |

The gain is 7.1 points (95% interval 5.2 to 9.0). The judge read each reply. These scores can't be compared with Memento's 72.4, which used other conversations and scoring.

**Search v3,** tuned on [memento-dev-v2](https://huggingface.co/datasets/Sajjadur/memento-dev-v2) after the test, raised the current value after a change from 88.0% to 94.6% on dev (MemScore 86.7 to 87.5). Run `eval.py --lookup v3 --prompt v3` to use it.

## What did not help

These were tried and left out of the release:

- An SFT round built mostly from Memento's own passing answers: 83.3 against 82.5 on dev, short of the bar it had to clear.
- 25 GRPO steps on top of this SFT: 86.6 against 86.5 on dev.
- Blending this SFT's adapter back towards Memento (88% and 75%): within noise of the full SFT.
