# Memento

[Qwen3-4B-Memento](https://huggingface.co/Sajjadur/Qwen3-4B-Memento): Qwen3-4B-Instruct-2507 after a LoRA SFT round and 75 steps of GRPO, both merged into the weights.

## Stage 1: SFT

- **Config:** `sft/sft-memory-v3.yaml`
- **Data:** `sft-v3/train.jsonl` from [memento-train](https://huggingface.co/datasets/Sajjadur/memento-train), 12,860 rows. Teacher conversations come from gpt-oss-120b and Mistral Large 3, and about 14% are self-distilled general rows that keep the base model's other skills. The builder is `sft/v3/`.
- **Settings:** LoRA rank 64, alpha 128, all attention and MLP projections, 2 epochs (308 steps), learning rate 1e-4, cosine schedule, rows packed to 8,192 tokens.
- **Result:** the merged model is [Qwen3-4B-Memento-SFT](https://huggingface.co/Sajjadur/Qwen3-4B-Memento-SFT).

```bash
python hfjobs/launch.py sft --hours 2 --bucket hf://buckets/<you>/<bucket> \
    --config sft/sft-memory-v3.yaml --data hf://buckets/<you>/<bucket>/data/sft
```

Put the training file in the bucket as `data/sft/train-v3.jsonl` first.

## Stage 2: GRPO

- **Config:** `grpo/grpo-rl-v2.yaml`, run with `--max-steps 75`. The config allows 150 steps, but the released model is step 75.
- **Data:** `rl-v2/train.jsonl` from [memento-train](https://huggingface.co/datasets/Sajjadur/memento-train): 400 train episodes, 100 from each of the four weakest areas (proactive constraints, relative dates, deletions and conversation memory). `grpo/build_rl.py` builds such a pool.
- **Settings:** starts from the merged SFT model, 8 generations per episode, beta 0.01, learning rate 5e-6, LoRA rank 64. Search `v2` and prompt `v2`.
- **Reward:** per category, from the code checks plus the judge on open questions, capped at $0.50 of judge spend per run.

```bash
python hfjobs/launch.py grpo --flavor h200 --hours 5 --bucket hf://buckets/<you>/<bucket> \
    --config grpo/grpo-rl-v2.yaml --model /outputs/<sft-run>/merged --max-steps 75 \
    --dataset hf://datasets/<you>/<rl-data>
```

## Results

Judged MemScore **72.4 ± 0.2** on the test split of [convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops) (300 episodes, 3 seeds, temperature 0, search `v2`, prompt `v2`), against 39.6 for the base model. The judge there read only the last line of each reply.

On two outside memory benchmarks it never trained on, scored once with the same harness and judge: LongMemEval-100 **38.0** (base 22.0) and LoCoMo answerable questions **29.9** (base 21.0). It answers more often, so it loses 20 points on LoCoMo's unanswerable questions (64.3 against 84.1), and forgetting barely carries over. Full table, cost and notes: [DECISIONS S91](../../docs/DECISIONS.md) and [WHAT_BROKE Training S44–S45](../../docs/WHAT_BROKE.md).
