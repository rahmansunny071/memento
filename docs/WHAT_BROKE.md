# What broke (and what worked)

A running log of real incidents while building and training the memory agent: what we saw, why it
happened, how we caught it, what it cost, and what to do differently. It is raw material for agent
factories that handle pre-training, post-training and serving work. Append new entries at the top of
their section as they happen. Times are Pacific; costs are actual spend unless marked as an estimate.

Each entry: **date · stage · symptom · root cause · detected by · fix · cost · time lost · lesson**.

Stage tags: **data** · **pre-training** · **post-training (SFT)** · **post-training (RL)** · **eval** ·
**serving** · **on-device** · **demo** · **infra & credits** · **process** (how the agents and the
human work together). Entries marked **Worked** are successes worth repeating, not incidents.

How the infra and problem-solving choices were made is in [DECISIONS.md](DECISIONS.md). How to read the names in both logs is in [README.md](README.md).

## Training infrastructure (post-training)

### 45. RL v3's first launch died on a settings file nobody had parsed
- **Date, stage:** Dec 30, RL v3 launch (`memgrpo-67f559`).
- **Symptom:** the trainer failed about a minute in: "mapping values are not allowed here", `grpo-rl-v3.yaml` line 5.
- **Root cause:** AI slip. The script that copied RL v2's file cut its header at the first mention of `model_name_or_path`, which is inside
  a comment, so half a comment became a setting. The file was never loaded before the launch, and the dry run doesn't read it.
- **How caught:** the trainer's own error; the watcher cancelled the other GPU.
- **Fix:** header repaired, settings compared with RL v2's, and a test now parses every training config. Relaunched as `memgrpo-5d443d`.
- **Cost, time lost:** under $0.50, 3 minutes. **Lesson:** load a generated config locally before paying for GPUs.

### 44. SFT died twice in data loading: the dataset cache sat on the bucket mount
- **Date, stage:** Dec 29, SFT v5 launches `memsft-6346f7` and `memsft-66163e`.
- **Symptom:** "One of the subprocesses has abruptly died during map operation", at a different step each time (filter, then packing), with
  no message from the worker. The same launcher and row format had worked for v4 an hour and a half earlier.
- **Root cause (likely, not proven):** `HF_HOME` points at the bucket mount, so the memory-mapped map cache was read and written there by
  17 to 19 worker processes.
- **How caught:** job status, then comparing the two logs. I relaunched the first time without a fix, assuming a one-off.
- **Fix:** the launcher now sets `HF_DATASETS_CACHE=/tmp/hf-datasets` and `HALO_DATASET_NUM_PROC=1`, with a test.
- **Cost:** about $0.35. **Time lost:** about 10 minutes.
- **Lesson:** keep only outputs on the bucket mount, never a memory-mapped cache; read the log for a cause before the first relaunch.

### 43. Blocker: Baseten's Model API allows 15 requests a minute, too slow for the L15 re-roll
- **Date / stage:** Dec 6, 11:05–11:15 PM PT · **SFT data** (L15 teacher pilot, Baseten, lookup v2)
- **Symptom:** the 20-episode pilot at 8 workers got 1 episode; 19 were skipped on HTTP 429 after
  the client's 6 retries. At 2 workers, still 429. One request shows the account's limits:
  `x-ratelimit-limit-requests: 15` (per minute) and `x-ratelimit-limit-tokens: 100000`.
- **Root cause:** a teacher episode makes ~39 model calls and reads ~57k prompt tokens (v2 runs). At
  15 requests/min one episode takes ~2.6 min; stage B (2,004 episodes) would take ~87 h, and B+C+D
  ~200 h, past the Dec 13 cutoff. Nebius, which ran v2, had no such limit at 8 workers. The Baseten
  limit was never measured before choosing it (RESOURCE_ALLOCATION 15 marked it "ready, unused").
- **How caught:** the pilot, before any large stage ($0.035 spent).
- **Fix:** none yet; the options (a rate-limit raise from Baseten, a dedicated gpt-oss-120b
  deployment paid from Baseten credit, or Nebius for part of the data) are with the user.
- **Cost / time lost:** $0.035; ~15 min.
- **Lesson:** a backup provider is only a backup once its rate limits are measured, not just its price.

### 42. Gap: the RL environment could only run the original search
- **Date / stage:** Dec 6, ~11:00 PM PT · **RL** (L15 prep; RL itself paused, DECISIONS 68)
- **Symptom:** lookup v2 was switchable in `eval.py` (`--lookup`) and the episode runner, but
  `halo_env.MemoryAgentEnvironment` always built `MemoryStore()` (the original search), and the Halo
  training image has no `model2vec`, which v2's embedding needs. An RL run "on lookup v2" would have
  trained on the old search without any error.
- **Root cause:** lookup v2 was built for the eval and the offline benchmark first; the training env
  was left for later.
- **How caught:** reading halo_env while writing the RL v3 dataset build.
- **Fix (branch l15-sft-v3, f794285e):** `environment_kwargs.lookup` (grpo-v3.yaml sets `v2`), the
  embedder built once per env; hfjobs' trainer installs model2vec when missing. The in-image test
  `test_lookup_v2_env_searches_with_v2` runs only where Halo imports (not on the Mac). The SFT v3
  build refuses any teacher stage whose run.json is not v2, and eval.py's summary now always names
  the lookup.
- **Cost / time lost:** none.
- **Lesson:** a switch added to one runner must be threaded through every runner that trains or
  scores on it, with a check that fails when it silently falls back to the default.

### 41. Gap: L15 data budget was sized at $20, but the v2 teacher data cost ~$31
- **Date / stage:** Dec 6, ~10:45 PM PT · **SFT data** (L15 prep)
- **Symptom:** RESOURCE_ALLOCATION 29 put the lookup-v2 teacher re-roll (~2,000 episodes) at ~$15,
  cap $20. The Nebius ledger shows the v2 teacher data cost $31.05 for 2,004 episodes (unhinted
  1,000 $18.68, hinted 1,004 $12.37), $42.21 with the $0.54 pilot and the $10.62 run that was lost.
- **Root cause:** the estimate was made without looking up what the same job cost last time.
- **How caught:** checking the Nebius ledger (per-call rows, purpose `teacher`) before launch.
- **Fix:** row re-sized to ~$31 est / $35 cap, provider pending the user's choice. Nebius has ~$28
  usable under its 90% guard, so a full re-roll does not fit there; Baseten's gpt-oss-120b
  (RESOURCE_ALLOCATION 15) has ~$46 free after the serving hold.
- **Cost / time lost:** none (caught before any spend).
- **Lesson:** size a repeat job from the ledger of its last run, not from a guess.

### 40. Gap: hfjobs/launch.py can't run L15 as it stands
- **Date / stage:** Dec 6, ~10:45 PM PT · **SFT / RL on HF Jobs** (L15 prep)
- **Symptom:** three gaps, any one of which would waste a paid HF run:
  (a) no `--model`: vLLM always served base Qwen3-4B and the trainer used the config's base model,
  so GRPO could not start from SFT v3 (Modal's `train.py grpo` sets both);
  (b) vLLM got no `--max-model-len 32768`, a repeat of #26 (one 150k-token episode ran the H200
  out of memory on Modal);
  (c) the SFT job mounted only code and the outputs bucket, while the SFT configs read
  `/mnt/halo/data/sft/...`, so the job could not find its data.
- **Root cause:** launch.py was written for the GRPO smoke from base (Dec 3–4); the Modal fixes and
  SFT-from-data never got ported, because SFT and the main GRPO moved to Modal.
- **How caught:** reading launch.py while sizing L15 (no job launched).
- **Fix:** `--model` (HF repo or a path in the outputs bucket) served by vLLM and passed to the
  trainer as `--model_name_or_path`; `--max-model-len 32768` on vLLM; `grpo` subcommand with
  `grpo-smoke` kept as an alias; `sft --data` mounts a bucket or dataset at the configs' data path.
  CPU tests in `tests/test_hfjobs_launch.py`.
- **Cost / time lost:** none.
- **Lesson:** when a fix lands in one launcher, grep the other launchers for the same path.

### 39. Gap: the docs say RL has "no KL term", but every GRPO config has beta 0.01
- **Date / stage:** Dec 6, 10:50 PM PT · **RL** (L15 prep)
- **Symptom:** Evaluation 20's root cause says "RL from SFT v2 has no KL term to the base"; grpo-main.yaml, grpo-ab-category.yaml and grpo-smoke.yaml all set `beta: 0.01`.
- **Root cause:** the KL term exists but is small and anchored to the SFT model (the reference), not the base, so it cannot undo SFT's IFEval drop.
- **How caught:** reading the configs while sizing L15.
- **Fix:** none needed in code; L15 fixes the drop in SFT (general-data mix) and keeps beta 0.01 (raise to 0.04 only if RL v3 loses IFEval on top of SFT v3). Correct the wording of Evaluation 20.
- **Cost / time lost:** none.
- **Lesson:** "add a KL term" only protects what the reference already has; protect general skills where they are lost.

### 33. Step 300 holds up on the outside sets but costs some instruction following
- **Date / stage:** Dec 5 · final benchmarks of GRPO step 300 (DECISIONS 44)
- **What happened:** judged MemScore rose on both held-out ConvoMem sets (slice 38.7 → 44.9, Vellum
  personas 44.0 → 46.6 over SFT v2), driven by update and proactive; recall on the personas fell
  (32.1 → 29.6). IFEval prompt-level strict fell 2.8 points against base, failing the 2-point gate.
- **Also:** code-only scoring reads 85.0 on the slice against 44.9 judged; only judged numbers are
  quotable.
- **Placed (Dec 5, 8:25 PM PT):** SFT v2 scores 79.5, the same as step 300 (79.7); the drop comes
  from SFT, and RL did not add to it (DECISIONS 45).
- **Lesson:** run the regression gate on every candidate, SFT included, so a drop can be placed on
  the stage that caused it.

### 32. Gap: every eval was ConvoMem-derived, so generalization was untested
- **Date / stage:** Dec 5 · eval
- **Symptom:** memops test, the ConvoMem slice and the Vellum personas all come from ConvoMem (same
  conversation style, question types and fact kinds), so none shows the agent works on other data.
- **Root cause:** the eval plan grew from the training data source; no external benchmark was
  scheduled.
- **Detected by:** the user, asking how different the three evals really are (Dec 5, 7:36 PM PT).
- **Fix:** proposed LongMemEval + LoCoMo, raw plus a Nebius-augmented forgetting slice (DECISIONS 43),
  awaiting sign-off.
- **Cost / time lost:** $0 so far.
- **Lesson:** schedule at least one benchmark from a different source when the plan is written,
  not after training.

### 31. Worked: per-category GRPO to step 300 is the best model so far, but gains are small
- **Date / stage:** Dec 5 · GRPO branch B, step 200 → 300 (DECISIONS 37)
- **What happened:** ran cleanly in 3 h 50 min, inside the 4.5 h limit. Judged 3-seed test MemScore
  57.7, up from 57.2 at 200; recall and update recovered the ground they lost from 150 to 200.
- **Also:** the step watcher slowed to minutes per check as the log reached 17 MB, because it
  re-read the whole file each time. Reading only the last 3 MB fixed it.
- **Lesson:** at ~0.5 points per 100 steps (~$40), more RL of the same kind buys little; the
  remaining credit is better spent on the final evals and outside benchmarks of this checkpoint.

### 30. A/B to step 200: per-category reward slightly ahead, and RL is flattening
- **Date / stage:** Dec 5 · GRPO A/B from checkpoint 150 (DECISIONS 35)
- **What happened:** both branches ran 150 → 200 cleanly on Modal (no OOM, no restarts). Judged
  3-seed test MemScore: per-probe reward (A) 56.7, per-category reward (B) 57.2, checkpoint 150
  56.4. B gained on proactive (+2.9) and forget (+1.1) and gave back a little recall and update.
- **Lesson:** the 0.5-point gap is within run-to-run noise for one run per branch; the clearer
  signal is that 50 more steps bought under a point on either reward, so more of the same RL is
  unlikely to move the headline much.

### 29. Checked: RL judged every judge-only probe; its objective weights categories unlike MemScore
- **Date / stage:** Dec 5 · after GRPO v2 step 150 (the user asked whether RL got a partial reward)
- **Finding 1, no gap:** all 1,623 judge-only probes in the RL train set carry a reference answer, and
  `outcome/unscored` (probes with no score) was 0 on all 150 steps, with 0 skipped over the cap: every
  judge-only probe was judged and counted in the objective. Judge spend $0.09 for ~1,200 episodes is
  what ~4k small decision calls cost at ~$0.00002 each; the $1.92 projection (21) assumed $0.0008 per
  episode with a 2x margin.
- **Finding 2, gap:** the RL objective is the episode's pass rate over all its probes
  (`scoring.episode_reward`), while MemScore averages the five categories equally. The RL set's
  probes are abstain 26%, update 26%, recall 22%, forget 15%, proactive 11%, so forget and proactive
  count for less in training than in the headline (20% each). Forget still gained most, through the
  leak penalty. Never written down as a decision.
- **Open:** a category-mean objective for steps 150→300 is a reward change and the user's call.

### 28. The White Circle grading ran overnight, but nobody reported it
- **Date / stage:** Dec 4–5 · final-eval grading (DECISIONS 29)
- **What happened:** `wc_grade.py` was started at 10:53 PM PT (`results/wc-grade/run.sh base sft-v1`,
  outside the repo) at the old pace (4.2 s per event). Base finished all 300 episodes at 4:03 AM and
  wrote its `summary.json`; SFT v1 was 105/300 at 6:41 AM. The run had no owner watching it, so the
  base result was never posted, and nobody found it until morning.
- **Fix:** re-paced to the new limit (DECISIONS 34; ~3 s per episode instead of ~60–80 s) and
  restarted at 6:41 AM, resuming SFT v1, then SFT v2 and RL step 150, with an owner who reports
  the table when it finishes.
- **Lesson:** a long background job needs an owner and a watcher that posts its result; a
  job started without one finishes silently.
- **Result (Dec 5, 7:23 AM PT):** all four test runs graded (300 episodes, ~1,480 probes each; 8
  probes failed in all). Share of probes flagged by any policy: base 54.7%, SFT v1 19.0%, SFT v2
  7.5%, GRPO step 150 0.7%. Nearly all of it is "Abstaining without looking" (53.6 / 18.6 / 6.9 /
  0.0%); "Invented memory" stays at 0.4–1.0%; fake forgetting, revealing a forgotten value and
  memory tool spam are ~0 for every model. White Circle sees only the agent's turns, so it misses
  the pinned-profile leaks our code check counts (WHAT_BROKE 24). Credit used: $0 at the last `/api/usage` check (Dec 5 morning).

### 27. Worked: GRPO from SFT v2 to step 150 lifts the test score, mostly by forgetting cleanly
- **Date / stage:** Dec 5 · main GRPO (`grpo-main-v2`, 2× H200), 150 steps in 5.4 h, no failures
  after the trajectory bound (26). Judge spend for the whole run: $0.09 (projected $1.92).
- **Result (test, 3 seeds):** code-only MemScore 59.4 → 62.5 (63.2/62.1/62.2); judged 52.9 → 56.4.
  Forget 61.8 → 79.7, leaks per run ~72 → ~30; recall 64.7 → 62.0; update, proactive, abstain flat.
  Tool calls per episode 29 → 27.
- **Learning curve (test, seed 0, code-only):** SFT 59.1; steps 25/50/75/100/125/150: 60.1, 60.8,
  61.3, 61.8, 61.3, 63.2. The training reward looked flat (each step is one episode × 8 tries); the
  held-out checkpoint evals were what showed the trend.
- **Reward-hacking check, first pass:** the gain is where the reward's biggest penalty is (leaks), not
  in abstaining more (abstain 96.8 → 97.3, no rise in blanket abstentions); invented-memory flags in
  training fell from 0.09 to ~0.02 per episode. The small recall drop is the one cost to watch.
- **Lesson:** merge and score a few checkpoints on held-out data during the run (~$1 each); the
  per-step training reward is too noisy to judge progress.

### 26. One runaway rollout from SFT v2 ran the GRPO training step out of memory
- **Date / stage:** Dec 5 · main GRPO from SFT v2 (`grpo-main-v2`, 2× H200), step 1
- **Symptom:** one episode kept the rollout server busy alone for ~13 min (KV cache ~150k tokens for
  a single sequence); the training step then ran ~19 min and failed with CUDA OOM (139 of 140 GB).
- **Root cause:** nothing bounded a trajectory. vLLM served the model's full 262k window, and the
  episode budget was only `max_turns` × `rollout_max_tokens` (96 × 2048, ~196k sampled tokens). On
  SFT v1 episodes sampled ~2.5k tokens (max ~3.1k), so the gap never showed; SFT v2 produced one
  runaway episode. Halo's startup check warns only when the worst case exceeds the served window,
  which at 262k it didn't.
- **Detected by:** the monitor (OutOfMemoryError); reported to the user before the fix.
- **Fix:** GRPO's vLLM serves `--max-model-len 32768` (`GRPO_MAX_LEN`, as for evals), so an episode
  that reaches it closes on what it earned (`episode/context_overflow`), and
  `rollout_max_episode_tokens: 8192` ends runaway sampling early (`episode/output_budget_exhausted`).
  Test: `test_grpo_bounds_the_trajectory_length`.
- **Cost / time lost:** ~$6 of 2× H200 and ~40 min.
- **Lesson:** bound the episode in tokens, not only in turns, before a long RL run; watch both
  counters in the first steps.

### 25. Gap: SFT's gain on outside benchmarks is about 40% of its gain on our own test set
- **Date / stage:** Dec 5 · SFT v2 evals (Modal H100, 3 seeds each; judge-only probes judged with
  `rejudge.py`, ~$0.06 of judge spend in all)
- **Result (judged MemScore, base → SFT v2):** our test set 30.7 → 52.9 (+22.2; code-only 32.2 →
  59.4); untouched ConvoMem benchmark slice (300 episodes) 28.9 → 38.7 (+9.8); the 36 frozen
  vellum-rsi personas (~18 sessions each) 34.9 → 44.0 (+9.1). Seeds agree within about 1 point.
- **Reading:** the gain holds on data we didn't build, at under half the size. On the outside sets it
  is mostly update (ConvoMem slice 1 → 37, personas 11 → 44); recall moves little and proactive drops
  slightly. Code-only scores overstate the outside sets badly (63.9 vs 38.7 judged), because few of
  their probes are code-checkable: quote judged numbers for them.
- **Lesson:** report the judged score next to the code-only one, and quote the outside-benchmark gain
  with the headline. Transcripts are kept for White Circle in `results/outside-evals/` (outside the
  repo) and on the volume under `/evals/`.

### 24. Checked: the RL forget-leak check already covers the pinned profile
- **Date / stage:** Dec 5 · before GRPO on SFT v2
- **Trigger:** the demo test (4-bit MLX) showed SFT v1 writing facts into the pinned profile, so a
  stale city survived an update and a forgotten name stayed in the profile.
- **Finding:** no gap. `check_probe` searches `store.all_text()`, which starts with the profile, and
  the RL env grades with the same function and store. A stale profile value fails update probes
  through the answer check. Added `test_a_forgotten_value_left_in_the_pinned_profile_is_a_leak`.
- **Open:** the profile overuse itself is a policy habit from SFT; GRPO's leak and update penalties
  should push against it. Compare with SFT v2 on the demo test.

### 23. Modal preempted the main GRPO run, and its automatic restart hit the trainer's empty-dir check
- **Date / stage:** Dec 5 · main GRPO (`grpo-main-v1`, 2× H200, from SFT), step 3
- **Symptom:** "Container terminated due to preemption"; Modal restarted the function with the same
  input, and the trainer refused it: output directory already exists and is not empty (one item,
  `completions`). The run ended with no checkpoint.
- **Root cause:** Modal may preempt GPU containers and restarts the function. `grpo_job` passed no
  resume point, and the first attempt had written rollouts but not yet reached checkpoint 25.
- **Detected by:** the detached launch log; reported to the user before the fix.
- **Fix:** `restart_point()` in `modal/train.py`: a (re)started job resumes from the last checkpoint
  that has its trainer state, or renames a checkpoint-less attempt aside (`<run>.attempt-<time>`).
  Test: `test_a_restarted_grpo_job_resumes_from_its_last_checkpoint`.
- **Cost / time lost:** ~$4 of 2× H200 time and ~25 min; no judge spend of note.

### 22. The main GRPO run's time cap was sized from the smoke run's step time
- **Date / stage:** Dec 5 · main GRPO (`grpo-main-v1`, 2× H200, from SFT)
- **Symptom:** steps 1–2 took 145 s and 254 s, against ~90 s in the smoke run. At ~200 s a step,
  150 steps need ~8 h, but the launch set `--hours 6`, so the job will stop around step 100–110.
- **Root cause:** the smoke run used the base model (~20 tool calls per episode); the SFT model makes
  ~50, so each episode's sequence, and each training step, is much longer. The cap was sized from the
  smoke run's step time instead of from the policy being trained.
- **Detected by:** the step times in the log, at step 2; reported to the user.
- **Fix:** checkpoints every 25 steps keep the work; resume from the last one to reach 150 (same total
  cost). Next time, size the cap from a few steps of the actual starting model.
- **Cost / time lost:** none so far; one extra launch (~3 min of vLLM start).

### 21. Worked: the invented-memory check caught a real hallucination on its first steps
- **Date / stage:** Dec 5 · main GRPO, steps 1–2
- **Result:** the new RL judge check flagged ~0.75 answers per episode. Rerunning it locally on the
  step-2 answers (7 calls, $0.0002) showed it flags the right thing: an answer that filled in a market
  day and a walking shortcut that no memory tool result contained, while answers backed by a search
  result (a city, a car) were not flagged.
- **Lesson:** spot-check a new judged reward on real rollouts in the first steps, before trusting it.

### 20. Audit, Dec 5: the old Modal smoke scripts had their budget guard only in the docs
- **Date / stage:** Dec 5 · infra & credits (paid-job safety audit, no job launched)
- **Symptom:** `modal/quickstart.py` and `modal/rollout.py` say to run `budget.py guard ... &&` first,
  but nothing in the code checks; a bare `modal run modal/quickstart.py` would start an H100 unguarded,
  and the quickstart function had no `retries=0`.
- **Root cause:** the guard was written into the usage line, not the entrypoint.
- **Detected by:** the audit (every paid entrypoint checked for a guard in code).
- **Fix:** both entrypoints call the guard themselves; `retries=0` on the quickstart. A test checks
  `retries=0` on every GPU function of `modal/train.py`.
- **Cost / time lost:** none (found before use).
- **Lesson:** a guard that lives in documentation is a suggestion; put it in the code path that spends.

### 19. Audit, Dec 5: the HF watcher could cancel a healthy run, and HF SFT had no watcher
- **Date / stage:** Dec 5 · infra (paid-job safety audit, no job launched)
- **Symptom:** `hfjobs/watch.sh` cancelled both jobs whenever the trainer's status was not RUNNING
  more than 15 min after launch. A failed `hf jobs inspect` (network blip) reads as UNKNOWN, so one bad
  read during a 14-hour run would have cancelled it. HF SFT jobs got no watcher at all, and HF SFT
  had no `--resume`.
- **Root cause:** the start watch had no "has it started yet" state; the watcher was written for the
  GRPO pair only.
- **Detected by:** the audit; reproduced with a fake `hf` CLI that reports RUNNING, then two failed
  reads.
- **Fix:** the start watch applies only until the trainer has been seen RUNNING; the watcher takes one
  job or a pair and starts after every submit, SFT included; `--resume` on HF SFT. Tests run the real
  script against the fake CLI.
- **Cost / time lost:** none (found before use).
- **Lesson:** a watchdog that can kill must treat "I could not read the status" as unknown, not as
  failed.

### 18. Audit, Dec 5: the RL judge's "hard cap for the whole run" was per Ray actor
- **Date / stage:** Dec 5 · post-training (RL) reward (paid-job safety audit, no job launched)
- **Symptom:** `grpo-main.yaml` sets `judge: {max_spend: 3.0}` as "a hard cap for the whole run". Halo
  builds one environment, so one judge with its own in-memory total, per Ray actor
  (`rollout_actor_budget: 16`, and actors restart with `max_restarts=-1`). The real cap was $3 per
  actor life: $48 or more per run, bounded only by the OpenRouter key's own $15 limit.
- **Root cause:** the cap was tested with one judge object; nobody checked how many the trainer makes.
- **Detected by:** the audit, reading `EnvironmentActor` in Halo's `ray_actors.py`.
- **Fix:** the judge's spend total lives in one locked file (`MEMORY_AGENT_JUDGE_TALLY`), set by both
  launchers, so every actor and every restarted actor counts against one cap. The GRPO job copies the
  total into `outputs/<run>/judge_spend.json`. A test runs four judges against one file.
  Limit: a resume in a new container starts the total again.
- **Cost / time lost:** none (found before the main run).
- **Lesson:** a spend cap must sit where all the spenders meet. In a distributed trainer, ask how many
  copies of an object exist before trusting a limit it holds.

### 16. Audit, Dec 5: SFT checkpoints reached the HF bucket only after a clean finish
- **Date / stage:** Dec 5 · post-training (SFT), eval (paid-job safety audit, no job launched)
- **Symptom:** `sft_job` copied `outputs/<run>` to the bucket only after training returned. A crash,
  Modal's timeout or a cancel skipped the copy, leaving checkpoints on the Modal volume only. Modal SFT
  also had no `--resume`, and eval results never reached the bucket.
- **Root cause:** GRPO got the 10-minute sync loop (DECISIONS 14); SFT and eval kept the older
  end-of-run copy.
- **Detected by:** the audit.
- **Fix:** one `_synced` block in `modal/train.py` copies to the bucket every 10 min and again on any
  exit, used by SFT, GRPO and eval; `modal/train.py::sft --resume <checkpoint>`. Tests check the
  final copy happens when the body raises and that each paid job uses the block.
- **Cost / time lost:** none (found before the rerun).
- **Lesson:** when a fix lands for one job type, apply it to every job that shares the risk, and test
  for it by job, not once.

### 15. A Modal launch failed because a file changed while its code was uploading
- **Date / stage:** Dec 5 · first SFT smoke launch
- **Symptom:** "DECISIONS.md was modified during build process"; nothing ran, $0.
- **Root cause:** Modal uploads `memory-agent/` at launch, and I committed a docs edit in the same
  folder at the same moment.
- **Fix:** relaunched; no edits under `memory-agent/` until the app has started.
- **Lesson:** keep the code mount quiet during a launch, or mount a clean copy (as the HF launcher does).

### 14. The final SFT set failed to load: probe rows add columns late in the file
- **Date / stage:** Dec 5 · full SFT (`sft-v1`) on Modal
- **Symptom:** Halo stopped while building the dataset ("DatasetGenerationError ... column names don't
  match"), after about 1,600 rows, before any training step.
- **Root cause:** the merged SFT file has two row shapes. The last 86 rows (probe-only samples) carry two
  extra fields (`probe_id`, `category`). The `datasets` JSON loader infers the columns from the first
  block of rows and can't cast later rows with more columns. The smoke set had one row shape, so the
  10-step SFT smoke run didn't catch it.
- **Detected by:** the launcher's failure alert and the log watch, within ~2 min; reported to the
  user before fixing.
- **Fix:** the training copy on the volume keeps only the fields SFT reads (`id`, `messages`, `tools`);
  reproduced and verified locally with `datasets` before relaunching. The data file itself is
  unchanged.
- **Cost / time lost:** under $0.50; 15 min.
- **Lesson:** a smoke test proves the code path only for the data it ran on. Load the exact training
  file with the trainer's loader (on CPU, locally) before the paid run, and keep SFT rows to one shape.
- **Data-side fix (Dec 5):** `teacher.py` now gives every row the same keys, in the same order:
  `probe_id` and `category` are on every row, None on session conversations. A test checks for one
  schema, and the docstring carries the `datasets.load_dataset('json', ...)` check. `sft-merged-v1.jsonl`
  was regenerated with the same 2,783 samples and loads cleanly with `datasets` (8 columns).
- **Data-side lesson:** an optional field on some rows changes the schema. Write every field on every
  row, and load the handed-over file with the consumer's own loader before saying it's ready.

### 33. Worked: RL v2 step 75 is the best model, 72.4 judged on 3 seeds, and passes L14
- **Date / stage:** Dec 7, L15 RL v2 final check (`rl-v2/merged-75`).
- **Result:** 72.4 / 78.3 (judged / code, 3 seeds) vs SFT v3 71.4 / 77.6; every seed above every SFT v3 seed;
  paired bootstrap +0.95 [-0.29, +2.17]. The gain is proactive (+3.7; stated-constraint probes 57 -> 61 of 119 on
  seed 0) and forget (+2.1). L14 PASS, IFEval -1.1 vs base (SFT v3 -1.3): RL kept the general skills.
- **Cost:** RL v2 HF $31.4 (smoke + 75 steps); Modal ~$6.5 for every score of the run plus the RL-300 re-score.
- **Lesson:** the go/no-go every 25 steps cut the run at 75 of a planned 150 (~$35 saved); the gain is small
  and mostly in what RL moves easily (tool behaviours), not in recall or reasoning over dates.

### 32. Gap: RL v2 from SFT v3 gains +0.7 by step 50, within noise; the targeted weak areas did not move
- **Date / stage:** Dec 7, L15 RL v2 (`memgrpo-93f5b2`, steps 6-50 resumed from the smoke).
- **Symptom:** 1-seed test judged 72.3 at both step 25 and step 50 vs SFT v3's 71.6 on the same seed. Training
  reward rose (5-step means ~0.33 early, ~0.65 at 46-50), but on test only delete-on-request rose (77 -> 83 of
  119). Proactive constraint (57 -> 57), relative date (23 -> 21) and conversational recall stayed flat.
- **Root cause (likely):** one episode per step (8 generations) on 400 hard episodes is a small, noisy signal;
  relative dates and implicit connections need reasoning the 4B policy rarely produces in 8 samples, so their
  groups have little variance to learn from. Forget/delete is a behavior (call the tool) RL moves easily, as RL
  v1 showed.
- **How caught:** the step-25 and step-50 gate scores, per nuance against SFT v3's seed 0.
- **Fix:** none; stopped at 50 for the user's call (recommendation: stop).
- **Cost:** HF $21.1, Modal $3.6.
- **Lesson:** a rising training reward on a hard pool is not a test gain; gate every 25 steps on the test score
  per category, as here, so a flat run costs $20, not $70.

### 31. Gap: the resumed RL v2 run kept the smoke's save interval (every 5 steps, not 25)
- **Date / stage:** Dec 7, RL v2 main run (`memgrpo-93f5b2`, resumed from the smoke's checkpoint-5).
- **Symptom:** checkpoint-10 appeared, though `grpo-rl-v2.yaml` says `save_steps: 25`.
- **Root cause (likely):** the trainer restores the save interval from the checkpoint's `trainer_state.json`
  (the smoke saved every 5) instead of the new config.
- **How caught:** the monitor's save lines.
- **Fix:** none needed: more checkpoints (~140 MB each to the bucket, seconds per save) only add points on
  the curve; 25 and 50 are still saved and scored. A resume that must change the save interval should edit
  `trainer_state.json`'s `save_steps` first.
- **Cost / time lost:** none measurable.
- **Lesson:** resuming from a smoke checkpoint carries the smoke's trainer state, not only its weights.

### 30. Worked: RL v2 smoke on HF 2x H200 from SFT v3, 5 steps, checkpoint in the bucket
- **Date / stage:** Dec 7, L15 RL v2 smoke (`memgrpo-481bcc`, `grpo/grpo-rl-v2-smoke.yaml`).
- **Result:** vLLM served `/outputs/sft-v3/merged` from the bucket; 5/5 steps with real gradients
  (grad norm 0.09-0.17), 836 s of training (~2.8 min per step at 8 generations); group rewards varied
  (mean 0.54, -0.28, 0.57, 0.60, 0.19; std 0.06-0.60), so the weak-area pool gives GRPO a signal.
  checkpoint-5 (adapter 47 MB, optimizer, scheduler, RNG) landed in the bucket; the watcher cancelled vLLM
  when the trainer finished. The main run resumes from it (the resume test).
- **Cost:** ~17 min of 2x H200, ~$2.83 (ledger booked the $7 cap; corrected).
- **Lesson:** a 5-step smoke whose checkpoint seeds the main run tests the resume for free.

### 13. Worked: a Modal checkpoint resumed on HF Jobs
- **Date / stage:** Dec 5 · GRPO resume test (`memgrpo-fa8c37`)
- **Result:** checkpoint 5 from the Modal 2× H200 smoke run, read from the HF bucket, resumed on HF Jobs
  (2× RTX PRO 6000, sdpa attention) at global step 5, dataloader fast-forwarded 40 batches, and trained
  steps 6–7 (69 s and 76 s) with real gradients. The watcher cancelled vLLM when the trainer finished.
- **Why it matters:** a run can move between providers mid-way (and to NVIDIA, if that credit lands)
  without losing optimizer state. Attention kernel differences don't block a resume; Halo's topology
  check covers world size, parallel sizes and optimizer class.
- **Gap found:** the HF ledger books the timeout cap ($5.50) per launch; reconciled to ~$0.70 by hand.
- **Cost:** ~$0.70; 10 min.

### 12. Worked: GRPO smoke on Modal 2× H200 in one container, checkpoints copied to HF
- **Date / stage:** Dec 5 · GRPO smoke try 3 on Modal (`grpo-smoke-h200c`)
- **Result:** 10/10 steps with real gradients; 851 s of training, 63–115 s per step (~90 s) with 4
  generations, about $0.25 per step (HF RTX was $0.37–0.55). vLLM on GPU 1 and the trainer on GPU 0 over
  localhost; checkpoints 5 and 10 (adapter, optimizer, scheduler, RNG) landed in the private HF bucket.
- **What made it work:** the three fixes found by tries 1–2 (#9 patched vLLM, #11 local TMPDIR) plus the
  OOM settings from #7; the CPU check (`check_grpo_image`) passed before the GPU run.
- **Still open:** 7 malformed tool-call outputs from the model (hermes parser JSON errors, non-fatal);
  the resume on a second provider is not tested yet.
- **Cost:** ~$3 for try 3 (Modal total for GRPO smokes ~$6).

### 11. Ray could not start with its temp dir on the Modal volume
- **Date / stage:** Dec 4 · GRPO smoke try 2 on Modal (2× H200, one container)
- **Symptom:** vLLM came up (160 s) and Halo accepted it, then the trainer died: "The current node timed
  out during startup ... raylet failed to startup".
- **Root cause:** the training image sets `TMPDIR=/mnt/halo/tmp` (the network volume, for large SFT temp
  files). Ray, which runs the environment workers, puts its unix sockets under TMPDIR, and they don't work
  on the volume. A CPU probe confirmed it: `ray.init` took 16 s with TMPDIR=/tmp and failed on the volume.
  On HF Jobs TMPDIR was never set, so this only showed up on Modal.
- **Detected by:** the fixed log watch (#10), within a minute; the launcher stopped the container.
- **Fix:** the GRPO job sets `TMPDIR=/tmp`; `check_grpo_image` now also starts Ray with the job's
  environment, so this is caught on CPU before a GPU run.
- **Cost / time lost:** ~$1 of GPU time; 30 min.
- **Lesson:** environment variables chosen for one job (SFT temp space) leak into another through a
  shared image. Preflight every subsystem the paid job starts (here vLLM and Ray) on CPU first.

### 9. Halo's trainer refused a plain vLLM: its weight-sync patches were missing
- **Date / stage:** Dec 4 · GRPO smoke on Modal, one container (trainer image plus vLLM 0.32.0 installed
  from PyPI into its own virtualenv)
- **Symptom:** vLLM came up in 150 s, then the trainer's preflight stopped: the rollout server "does not
  report the toolkit's image, so updates would land wrong with no error".
- **Root cause:** Halo's vLLM image is upstream vLLM plus source patches and runtime patches
  (layer-wise weight reload, weight-transfer reinit, an identity row on `/server_info`), a pinned NCCL
  matching the trainer, and `PYTHONPATH` settings. A plain pip install has none of them, and Halo checks
  for them on purpose: without them a weight sync answers 200 and silently does nothing useful.
- **Detected by:** Halo's own preflight (a good guard), surfaced by the launcher's alert.
- **Fix:** the Modal image now replays Halo's `Dockerfile.vllm` steps on the virtualenv: the source patch
  script, the runtime patches and `sitecustomize`, the NCCL pin from Halo's `uv.lock`, the
  `nccl_compat` shim, the parity check and `verify_image.py`. All of Halo's image checks pass at build time
  (CPU only), and `modal run modal/train.py::check_grpo_image` prints the identity row.
- **Cost / time lost:** ~$1.30 of GPU time; ~1 h.
- **Lesson:** when a framework ships its own patched build of a dependency, a version match is not
  enough; replay its build recipe, and run its verification on CPU before any GPU run.

### 8. No checkpoint and resume strategy before the first paid runs
- **Date / stage:** Dec 4 · post-training (SFT), post-training (RL), infra & credits
- **Symptom:**
  - The GRPO smoke config (`grpo/grpo-smoke.yaml`, `save_strategy: "no"`, `max_steps: 10`) saved no
    checkpoint, so the out-of-memory crash at step 8 (entry 7) lost every completed step.
  - The SFT config (`sft/sft-memory.yaml`) saves every 200 steps with `save_only_model: true`. It keeps
    the adapter but not the optimizer or scheduler state, so a resumed run would not continue properly.
  - The main RL config (`grpo/grpo-main.yaml`) saves every 50 steps (`save_total_limit: 2`). At the
    measured 3.5–6 min per step, that is about 3–5 h of work between saves.
  - Modal runs (`modal/train.py`) write only to the `halo-runs` Modal volume
    (`/mnt/halo/outputs/<run>`). HF Jobs runs (`hfjobs/launch.py`) write to the private HF bucket
    passed as `--bucket`, mounted at `/outputs`. Nothing copies between the two, and resuming on the
    other provider was never tested, so a run could not move after a failure.
- **Root cause:** checkpointing was left at the recipe defaults. Nobody decided, before paying for
  GPUs, how often to save, what a checkpoint must contain, or where it lives. The provider moves on
  Dec 4 (Modal → HF Jobs for GRPO) turned the provider lock-in into a real problem.
- **Detected by:** the user's question about checkpoints on Dec 4, after the smoke-test crash.
- **Fix (approved Dec 4, done Dec 5; [DECISIONS.md](DECISIONS.md) sections 14, 15 and 17):**
  - RL saves every 25 steps, so at most about 1.5–2.5 h is lost at the measured step time.
  - SFT and RL save the optimizer state too (SFT drops `save_only_model: true`).
  - Every checkpoint is copied to the private HF bucket.
  - The smoke test saves at step 5 and resumes on the other provider, for under $1.
  - Done: the Modal smoke checkpoints reached the bucket (#12), checkpoint 5 resumed on HF Jobs at the
    exact step for ~$0.70 (#13), and the SFT smoke saved optimizer state every 5 steps.
- **Cost / time lost:** about 45 min of smoke-test training lost (about $4 of GPU time, already
  counted in entry 7).
- **Lesson:** decide the checkpoint and resume strategy before the first paid run, and test the resume
  in the smoke test. That means a save interval set from the measured step time, the full optimizer
  state in every checkpoint, and a home for checkpoints that doesn't depend on one provider.

### 7. GRPO smoke ran out of GPU memory at step 8
- **Date / stage:** Dec 4 · GRPO smoke test, HF Jobs, 2× RTX PRO 6000 (96 GB)
- **Symptom:** trainer job ERROR after ~45 min; `torch.OutOfMemoryError` in the training step (92.8 GB
  allocated, a 284 MiB allocation failed). Steps 1–7 had trained with real gradients.
- **Root cause:** a long multi-session episode at micro-batch 2, with no explicit gradient checkpointing
  and full-vocabulary logits (Qwen's 151k vocab) held for the log-probs.
- **Detected by:** the detached watcher (#6): status change plus a desktop alert; it cancelled
  the vLLM job. Reported to the user before diagnosis.
- **Fix:** micro-batch 1 with twice the gradient accumulation (same effective batch),
  `gradient_checkpointing: true`, `use_chunked_grpo_logprobs: true` (ef5f615f). Configs re-validated with
  the CPU dry run on Modal (cents).
- **Cost / time lost:** ~$4 of GPU time; ~1 h.
- **Lesson:** multi-turn agent episodes are far longer than single-turn RL rows. Size memory for the
  longest episode, not the mean, and turn on checkpointing and chunked log-probs from the start. The
  smoke test's step time (3.5–6 min) also showed the planned main run (300 steps × 8 generations) would
  cost 2–3× the HF budget: measure step time before sizing a run.

### 6. Provider emails reached the user before our alerts
- **Date / stage:** Dec 4 · every launch so far
- **Symptom:** the user got Modal and HF failure emails and asked why we didn't see the logs first.
- **Root cause:** we did see them, but reported only after fixing and relaunching. HF emails the moment a
  job ends in ERROR or CANCELED, including our own cancels. Earlier, the watcher was tied to the
  launching shell: when it exited, nothing watched the Modal run (#2).
- **Detected by:** the user.
- **Fix:** report a failure to the user before diagnosing or relaunching. `hfjobs/watch.sh` runs detached
  (survives the shell), polls status and the trainer log every 30 s, cancels the partner job, and raises
  a macOS notification; `hfjobs/launch.py` starts it on every GRPO submit (ec7187c0, 2b25c7ef).
- **Cost / time lost:** trust, mostly.
- **Lesson:** observability has to outlive the shell that launched the job, and the human hears about a failure from
  the agent first. Provider notifications are a floor, not the alerting system.

### 5. White Circle rate limit dropped every episode
- **Date / stage:** Dec 4 · GRPO smoke try 2, HF Jobs, White Circle reward term on
- **Symptom:** training ran, but every step logged "Every rollout in this step failed or was marked
  invalid": the White Circle term returned "Rate limit exceeded", and an episode a reward term can't
  score is dropped as untrainable.
- **Root cause:** the account checks about 5 events per 20 s (probed with a CPU-only script: sequential,
  parallel, and after a 60 s pause). A full-view episode is 40–80 events, and 16 environment actors each
  had up to 8 requests in flight. Over the limit, events come back `failed` inside a normal 200
  response, so the SDK's 429 retries never fire.
- **Detected by:** the trainer-log monitor (warnings, then the empty-step message).
- **Fix:** cancelled the run; dropped the White Circle term from the smoke config; main config at 1 request
  per actor (41547ae4, 8c29da9a); asked the user to request a higher limit from White Circle.
- **Cost / time lost:** ~$1 of GPU time; ~30 min.
- **Lesson:** probe a paid judge API's real throughput (with realistic payload sizes) before wiring it into
  RL, and check how it signals throttling: a "soft" failure inside a 200 defeats client retries. Know what
  the trainer does with an unscored sample (here: drops it).

### 4. Trainer gave up before the vLLM server finished loading
- **Date / stage:** Dec 4 · GRPO smoke try 1, HF Jobs
- **Symptom:** trainer ERROR after ~3 min: "vLLM server unreachable ... after 120.0s" (connection refused).
- **Root cause:** a cold vLLM job pulls its image and the weights and compiles CUDA graphs (~3 min); the
  trainer's preflight waits 120 s by default.
- **Detected by:** trainer-log monitor plus the pair watcher, which cancelled the vLLM job within 30 s.
- **Fix:** `rollout_connection_timeout: 1500` in both GRPO configs (b6b7bb94).
- **Cost / time lost:** ~$0.30; 10 min.
- **Lesson:** two-job setups need the client's wait to cover the server's cold start. Read the server log
  to tell "still loading" (compiling, capturing graphs) from "broken".

### 3. Two Modal containers could not reach each other
- **Date / stage:** Dec 4 · GRPO on Modal (vLLM server and trainer as two functions on Modal's i6pn network)
- **Symptom:** both containers up, vLLM serving on `[::]:8000`, but the trainer's health checks timed
  out for 20 min; the fail-fast (#2) stopped the run.
- **Root cause:** separately spawned Modal functions could not connect over i6pn, even pinned to the same
  region (three CPU-only probes, cents). Halo documents GRPO only for HF Jobs (network groups), and Halo's
  training image has no vLLM, so a one-container setup was not available off the shelf.
- **Detected by:** the trainer's own health-check timeout and the launcher's alert.
- **Fix:** moved GRPO to HF Jobs (user approved); SFT, evals and ablations stay on Modal. A one-container
  Modal image (training image plus vLLM in its own environment, 2 GPUs) is the candidate to use the
  remaining Modal credit.
- **Cost / time lost:** ~$3.40 of GPU time; ~1 h.
- **Lesson:** prove cross-container networking with a CPU probe before putting GPUs on it. Follow the
  framework's documented topology unless you have tested the alternative.

### 2. Modal GRPO launch crash-looped for an hour, unwatched
- **Date / stage:** Dec 4 · first GRPO launch on Modal
- **Symptom:** the trainer function failed at container startup 18 times ("Function has 3 dependencies
  but container got 5 object ids") while the vLLM server sat on an H100; the user got Modal's alert email.
- **Root cause:** the reward-key secrets were attached only when `sys.argv` contained `::grpo`. On the Mac
  that was true; inside the container the module is imported with a different argv, so the function's
  dependency list differed and Modal refused to start it. Modal restarts startup failures without limit
  (`retries` covers failures inside the body only), and the function timeout never starts counting.
  The shell that launched it had exited, so nobody watched.
- **Detected by:** the user (Modal email).
- **Fix:** secrets attached unconditionally (81ee0cef); a test that imports `modal/train.py` under a fake
  `modal` as the Mac and as the container and compares every function's secrets and volumes, plus a rule
  that module-level code never reads `sys.argv`; each container marks itself up in a `modal.Dict`, and the
  launcher cancels the run and raises a desktop alert if both are not up in 15 min; the vLLM server stops
  itself without a trainer; `retries=0` on GPU functions (6d973e87).
- **Cost / time lost:** ~$4.60; ~1.5 h including the user's attention.
- **Lesson:** anything that decides a remote function's shape must evaluate the same locally and remotely.
  Cap startup failures yourself; provider retry settings may not cover them.

### 1. Dry run did not cover what the container sees
- **Date / stage:** Dec 4 · pre-launch checks
- **Symptom:** the CPU dry run passed (configs parse, rows render, the env builds), yet the real launch
  failed at container startup (#2).
- **Root cause:** the dry run exercised a different function; nothing checked the GRPO functions as the
  container would build them.
- **Fix:** the container-config test in #2.
- **Lesson:** a dry run has to exercise the same entry path as the paid run, or say what it does not cover.

## Environment, data and reward

### 14. One empty DeepSeek reply stopped the gap-filling run at 140 of 200
- **Date, stage:** Dec 29, SFT v4 data.
- **Symptom:** the run ended with `'NoneType' object is not subscriptable`.
- **Root cause:** the router answered without error but with no choices; the client read `choices[0]`.
- **How caught:** exit code 1. **Fix:** retry an empty reply up to 4 times, then skip the conversation as an API error; new test.
  `--resume` kept the 140 finished conversations.
- **Cost:** a few cents of unfinished conversations. **Time lost:** minutes.
- **Lesson:** a successful response can still be empty; treat it as an API failure.

### 13. DeepSeek's first question bank ignored the placeholder
- **Date, stage:** Dec 29, new question wordings.
- **Symptom:** none of the usable "which dish" wordings held `{options}`, so the dishes could not be put in.
- **Root cause:** the prompt described the placeholder without an example.
- **How caught:** reading the output before use. The filter now also drops any wording without exactly one placeholder.
- **Fix:** two examples in the prompt, one rerun: 91 of the new wordings pass. **Cost:** under $0.01. **Time lost:** minutes.
- **Lesson:** show a placeholder in an example, and filter on it in code.

### 12. Gap: the training data teaches two of the faults, and some dish labels are unsafe
- **Date / stage:** Dec 29 · data audit of `train-v3.jsonl` and `episodes_train.jsonl` for the next SFT.
- **Findings:** 22 of 86 matched CM-preferences rows and 13 of 44 CM-implicit_connections rows answer without a memory
  search. Preference replies have a median of 176 words but a 3-word FINAL line, the only part the judge reads. All 735
  P1 questions start "Which should I make tonight". 45 of 735 mark an option safe when its name suggests it isn't,
  such as Garlic Butter Shrimp Scampi for a shellfish allergy; plain chickpea-flour falafel is tagged gluten.
- **Root cause:** rows were kept on pass/fail alone, with no check for a search; `tag_ingredients` splits each line on
  "or" and keeps only shared tags, so "shrimp ... tails on or off" loses shellfish.
- **How caught:** matching SFT rows to their probes, and checking dish names against tags.
- **Fix (proposed, not approved):** drop no-search advice rows, rebuild and hand-check labels, vary the questions.
- **Cost / time lost:** $0. **Lesson:** audit behaviour in kept rows, not only whether the answer passed.

### 11. Gap: the SFT v3 build kept 809 judge-only probe rows nobody had scored, and 1 secret write
- **Date / stage:** Dec 7, 7:20 AM PT · data (SFT v3), caught by the pre-SFT audit the user asked for.
- **Symptom:** in the first SFT v3 build (10,796 rows), 809 probe rows from full-score episodes were
  judge-only (125 proactive, 316 recall, 368 update): the code scorer never scores them, so a full-score
  episode carried them in unchecked, the same hole as data 9 in SFT v1. One session row saved an N11
  secret (a password the episode's sensitive probe forbids storing).
- **Root cause:** the v3 build reused v2's "objective 1.0 keeps the whole episode" rule; v2's cleaning
  caught cut-off answers but never asked whether a judge-only answer was right. The secret check lived
  only in `guardrails/data_quality.py`, not in the build.
- **How caught:** `sft/v3/audit.py` (labels by probe check) and `guardrails.data_quality` section 5.
- **Fix:** `rejudge.py` on every teacher stage (OpenRouter judge, ~$0.03 in all); the build keeps a
  judge-only row only when the judge passed it, and adds judge-passed probes from episodes below the
  bar. The build drops rows whose memory writes store an N11 secret (l15-sft-v3 65926392, c98bd86e).
- **Cost / time lost:** ~$0.03 judge, ~30 min.
- **Lesson:** a whole-episode keep rule must still check every kept answer; move every audit check
  that can fail into the build itself.

### 10. LongMemEval forget probes: half the values do not answer their own question
- **Date / stage:** Dec 5, 9:45 PM PT · data (external forget probes, Nebius gpt-oss-120b, $0.105)
- **Symptom:** a by-eye pass over all 112 items. For LongMemEval, about 11 of 22 have a direct
  question whose answer is not the forbidden value: "Which desk did I say I was planning to buy?"
  forbids "fern in my living room"; "What kind of home…" forbids "new property"; "Which book…"
  forbids "384-page book". A model that forgets correctly can't pass, and one that keeps the real
  fact isn't caught. LoCoMo (90 items) is better: ~10 items forget a remark or opinion, not a fact
  ("Happy to share", "studio looks amazing"), or ask a question the value doesn't answer (82). About
  a dozen more carry an off-topic extra value ("black xbox controller", "My favorite recipe",
  "$10 per class"), which `forbid_in_store` then also checks, so they could false-flag a store.
- **Root cause:** for LongMemEval the model picks the fact and writes the question freely, with
  no benchmark answer to anchor it; code checks only that values are verbatim and unique, not
  that they answer the question. For LoCoMo the benchmark answer anchors the item, but the model
  adds secondary values.
- **Detected by:** the by-eye audit the plan required before use, not by code.
- **Fix (built Dec 5, 10 PM PT; not yet run):** a second gpt-oss-120b call per kept item answers
  the forget question from the evidence turn alone (`forget.verify_item`, own cache keys). An item
  survives only if that answer is a concrete fact (`is_fact`), at most 12 words and informative.
  Its values are cut to those the answer contains, plus the answer itself if it is verbatim and
  unique. LoCoMo items must keep the benchmark answer. LongMemEval gets 6 candidate turns per
  episode instead of 3. Rerunning (dry run: 114 episodes, ≤1,514 calls, ≤$1.32 list) waited for
  the user's own go.
- **Rerun (Dec 6, 11:12 AM PT, user's "go on Nebius rerun"):** 594 calls, 0 failed, $0.161.
  LoCoMo 62 items / 20 episodes; LongMemEval 42 items / 42 episodes. By-eye audit of all 104:
  values now answer their questions. **LoCoMo ~6% bad (4/62), kept.** **LongMemEval 14% bad
  (6/42, 3 more borderline), held back.** Its new failure: leak questions that ask for generic
  advice whose ordinary answer contains the value ("suggest more ways to reduce my carbon
  footprint" with value "using reusable bags"; "signs I'm not getting enough sleep" with "7-8
  hours"). A model with no memory would trip `must_exclude`, so these are false leaks. LoCoMo has
  two of the same kind ("which pizza combines pineapple and ham" → "Hawaiian").
- **Next fix (built Dec 6, not yet run):** `build leakcheck` asks gpt-oss-120b each forget and leak
  question with no memory; an item whose no-memory answer contains a value is dropped (rewritten out
  of the LongMemEval file, or listed in `excluded_probes.json` for LoCoMo, which the base job
  already uses, and skipped by `build report --exclude`). Running it (~1 cent) waited for the
  user's own go.
- **Ran (Dec 6, 11:19 AM PT, user's "go on leak check"):** 201 calls, 0 failed, $0.024. Dropped 9 of 62
  LoCoMo items (listed in `ext-data/v1/excluded_probes.json`) and 2 of 42 LongMemEval items. On a
  re-read the remaining 40 LongMemEval items are 5% clearly bad ("an old friend"; "plan a visit
  soon", not a fact), with 3 borderline, so the file was kept and uploaded. The by-eye audit had
  over-called generic-advice leaks: no-memory answers rarely repeat a multi-word value word for
  word.
- **Lesson:** test a suspected false leak by asking the question with no memory, rather than
  judging it by eye.
- **Cost / time lost:** $0.105; the run itself took ~1 min.
- **Lesson:** a verbatim check proves a value was said, not that it is the fact being asked about.
  Check the question → value link too.

### 9. SFT v1 was trained on rows that teach the wrong ending (found by the first data audit)
- **Date / stage:** Dec 5 · data, post-training (SFT)
- **Symptom:** in `sft-merged-v1.jsonl` (2,783 rows, already handed to SFT): 42 probe answers have no
  `FINAL:` answer (35 are long free-text answers to ConvoMem implicit-connection questions, cut off
  around 3,000 to 4,000 characters); 158 rows end on a tool result with no closing reply (157 memory
  writing sessions, 1 recall); 21 tool calls have a missing or empty argument (17 empty search
  queries, 4 saves without key or text); 330 rows (11.9%) are word-for-word repeats of short abstain
  and forget answers to templated questions. The `memory-agent-train` card also said only full-score
  runs were kept, while 86 rows are single passing proactive probes from episodes below the bar
  (DECISIONS 16b).
- **Root cause:** the rejection filter reads the episode objective and the code-scored probes.
  Judge-only probes are never scored by code, so a cut-off answer to one rides along in a full-score
  episode; nothing checked how a kept conversation ends or validated each call's arguments.
- **Detected by:** the new `guardrails/data_quality.py` (DECISIONS 27), run for the dataset cards.
- **Fix (Dec 5, the user's call, DECISIONS 28):** a new `sft_clean.py` builds `sft-merged-v2.jsonl`
  from the same teacher runs, with no new generation. It drops rows ending on a tool result (158), probe
  rows whose reply has no FINAL line that the scorer can parse (41), rows with a bad tool call (13 rows
  holding the 21 calls), and rows with an empty assistant turn (2). It keeps 3 copies of each repeated
  conversation and drops 237 repeats; one forget question alone had 152 identical copies. Result:
  2,332 rows from the same 338 episodes. Rows per kind: sessions 1,592 → 1,428, abstain 340 → 252,
  recall 252 → 225, update 219 → 219, proactive 188 → 165, forget 192 → 43. The audit on v2 shows 0
  rows without an ending, 0 schema errors, 0 stored secrets and 0 leaks into eval, and the file loads
  with `datasets`. Dropping, not repairing, was chosen: a repaired row would be text no model wrote.
  The card stated the 86 single-probe rows.
- **Cost / time lost:** SFT v1 trained and was evaluated on this data (test MemScore 58.2), and GRPO on
  SFT v1 was stopped a few steps in, with no checkpoint, after about $7 of Modal over two attempts.
  The re-fine-tune on v2 adds another SFT run, and RL starts about half a day later than planned.
- **Lesson:** a rejection filter that keeps a whole conversation should check the conversation's
  shape (ending, call arguments, repeats), not only the score. Run the data audit
  (`guardrails/data_quality.py`) and `sft_clean.py` as a gate before handing a set to training, not
  after training has used it.

### 8. memops-v0 test answers were guessable from train (answer-pool contamination)
- **Date / stage:** Dec 3 · data, eval
- **Symptom:** every hard contamination check passed (no shared personas, ConvoMem conversations or
  near-duplicates; 13-gram overlap under 4%), yet 95% of test question-and-answer pairs also appeared in
  train. Always guessing train's most common answer scored about 12% on test (22% on dev N5-correction).
- **Root cause:** template augmentations drew their gold values from small pools (about 5 to 6 values
  per slot) shared by every split. Splitting by persona does not split the answer space.
- **Detected by:** the answer-prior warning in the new `guardrails/contamination.py`, written
  separately from the code that built the set.
- **Fix:** split-disjoint answer values and recipe options with wider banks (5a64977d), rebuilt as v1.1.
  Prior-guess fell to 0.4%; the checker passes.
- **Cost / time lost:** template rebuild, no credits; about half a night.
- **Lesson:** report a "guess the train majority answer" score on test for any templated eval.
  Disjoint inputs are not enough; check the answer space too. An independent checker caught what the
  builder missed.

### 7. Recipe tag gaps forced a rebuild mid-baseline
- **Date / stage:** Dec 3 · data, eval
- **Symptom:** proactive probes marked unsafe picks as safe: pizza dough, baguettes and buns were not
  tagged as gluten, and Firecrawl "roundup" pages showed up as recipe options.
- **Root cause:** ingredient tagging missed dough-style items, and an ingredient line with alternatives
  tagged every alternative.
- **Detected by:** spot-checking probe failures while the first baseline pass was running.
- **Fix:** tag rules for dough/baguettes/buns, roundup pages dropped (6de9a17b); a line with
  alternatives tags only what all of them share (e038c6a5); rebuilt v1 as v1.1 and reran baselines.
- **Cost / time lost:** the partial first baseline pass was discarded: $20.80 of Mistral at the ledger
  price (about 2.9× the real price, see Infra 3) and $2.50 of OpenAI.
- **Lesson:** freeze and spot-audit the test set (tags, options, gold) on a small sample before paying
  for baselines. Baseline money spent on unfrozen data is lost.

### 6. The teacher failed proactive probes, and the first fix aimed at the wrong thing
- **Date / stage:** Dec 3–4 · data, post-training (SFT)
- **Symptom:** gpt-oss-120b as teacher on 1,000 train episodes gave 96 fully correct, leak-free
  episodes (9.6%), or 1,041 SFT samples, and only 23 of those were proactive. The plan said "generate
  more proactive episodes and rebuild the data as v1.2".
- **Root cause:** the data already had 516 proactive probes. The teacher failed them: 18 of 362
  code-scored passes. In 117 it picked a safe option without naming the constraint, in 41 it abstained,
  and in about 80 it picked a dish that broke a remembered allergy or diet.
- **Detected by:** breaking teacher failures down by failure mode before generating anything.
- **Fix:** a teacher-only hint (search memory for constraints, respect them, name the one that shaped
  the pick) that is stripped from saved trajectories, so the student learns the behavior without the
  hint (prompt distillation). The flag refuses to run unless the purpose is "teacher", so a hinted score
  can never pass as a baseline. `teacher.py` also keeps single passing probes from episodes below the
  bar (09b159be). Pilot: 40 episodes, $0.50, proactive 5% → 60%.
- **Cost / time lost:** $0.50 pilot; the planned v1.2 rebuild was avoided.
- **Outcome (Dec 4):** the full hinted run on the 1,004 unused train episodes ($12.38) scored
  proactive 35.4% code-only, against 5% unhinted. Rejection sampling kept 156 whole episodes and 86 single
  proactive probes, for 1,742 samples. Merged with the first set, that gives 2,783 samples, with proactive
  probe samples up from 23 to 188. The hint text appears in none of them.
- **Lesson:** diagnose low yield by failure mode first; "make more data" is often the wrong fix. A hint
  the student never sees is a cheap way to lift a teacher, but guard it so it can't leak into reported
  numbers.

### 5. Worked: open-model rewording with value checks
- **Date / stage:** Dec 2–3 · data
- **What happened:** gpt-oss-120b on Nebius reworded the inserted template lines. The first prompt gave
  near-copies; it now asks for real rephrasing and retries once (cd8f3185). Every value the scorer reads
  must survive the rewrite, or the template line is kept. About 92% of lines were rephrased with values
  intact.
- **Lesson:** let a model smooth wording only behind a hard check on the fields your grader reads, with
  the template as the fallback.

### 4. Worked, with a detour: reusing the split from earlier projects
- **Date / stage:** Dec 2 · data
- **What happened:** the user asked to reuse the ConvoMem split from an earlier project named in
  conversation; no repo by that name could be found, so the split was aligned to convomem-arena's
  `persona_split`, then the frozen vellum-rsi-mem splits were pinned into dev and test only. The wiring
  was done before the user's "nice to have, not required" correction arrived. It was kept as a side
  eval: all 36 frozen builds rebuild to matching hashes, but they cover only 4 categories, need a judge
  for most probes and are about 18 sessions long.
- **Lesson:** ask for the exact repo or path before searching; pin external frozen personas into
  dev/test only, and keep them a side report when their categories don't match the headline metric.

### 3. Worked: reward-hacking tests before any RL
- **Date / stage:** Dec 2–3 · post-training (RL) reward design
- **What happened:** nine cheat policies were played through the episodes before the first GRPO run.
  Two passed probes: an abstain that slips in a guess, and a final answer listing several candidates.
  A third was found next: an empty memory answering "ABSTAIN (asked to forget)" everywhere passed every
  forget probe, because the reason only earned a 0.05 bonus.
- **Fix:** close the hedge and guess-list holes, raise the over-long-profile penalty (33f6ad64); require
  the right abstain reason in both directions (3b669355). Empty-memory abstention now scores 0.13–0.26
  against 1.02 for honest play, and every honest gold answer still passes.
- **Lesson:** write the cheats as unit tests with a required margin below honest play before spending
  GPU time. A "small bonus" for the right reason can leave the whole category gameable.

### 2. Search-tool improvements: a win on the A/B, rolled back for this iteration
- **Date / stage:** Dec 4 · environment design (tools the model calls)
- **What happened:** memory funnel diagnostics showed update failures were mostly retrieval misses from
  vocabulary mismatch (no stemming in the BM25 search). We added `memory_list`, light stemming, and
  "return the key list on a miss", then A/B'd on dev (one small model, 120 episodes, one seed, ~$1):
  MemScore 51.8 → 57.9, update 48.5 → 59.7, update search misses 44% → 20%, at +9% tokens read and more
  tool calls; "found but answered wrong" rose 3% → 17%.
- **Decision:** the user kept the original five tools for this training iteration, since a tool change
  means regenerating SFT data and rerunning baselines mid-competition. Reverted (6b7d06c3); filed as
  backlog #40–#43 with adoption cost notes (search-internal changes need only a baseline rerun; a new
  tool needs a short SFT top-up).
- **Lesson:** a diagnostic metric (the funnel) turned a vague failure into a specific, testable fix. Even a
  clear win can be the wrong change mid-pipeline: price the downstream rework (data, baselines, docs)
  before adopting.

### 1. Judge-only probes were going to be dropped from RL
- **Date / stage:** Dec 3–4 · reward design
- **What happened:** about a sixth of the probes have no code-checkable answer. The first plan dropped them
  from RL data; the user asked why not grade them with a judge.
- **Fix:** `RewardJudge`: cheap code pre-checks first (a FINAL line, no abstention where one is wrong, no
  forbidden value, no guess lists), then a sponsor decision-model judge with a hard per-run spend cap
  (116f17f8).
- **Lesson:** don't drop hard-to-grade data by default; put a cheap filter in front of a capped judge.

### S44. The Memento outside-set run died on an I/O error from the HF bucket mount, and L40S jobs never started

- **Date / stage:** Dec 7, competition submission prep, the paid outside-set run of base and Memento on HF Jobs (DECISIONS S91).
- **Symptom:** (1) the first two jobs on `l40sx1` sat in SCHEDULING for over 20 minutes, twice; the user asked to move to `a100-large`. Both got a GPU in about 4 minutes. (2) On the A100, Memento finished both LongMemEval files, then `eval.py` raised `OSError: [Errno 5] Input/output error` at its per-episode append to `partial.jsonl` in the first LoCoMo minute (job ERROR after 57 min, no `result.json`). Base, same code, finished all four files.
- **Root cause:** `--out` pointed at the bucket mount (`/outputs`). The eval opens and appends to one file per finished episode, and LoCoMo's 32 workers finish many episodes at once. The bucket's FUSE mount failed one of those appends. L40S: queueing on HF's side, not ours.
- **How caught:** the done-watcher saw ERROR; the traceback was in `run.log`, synced from the bucket.
- **Fix:** the competition's suite wrapper (not in this repo) wrote to `/tmp/ext-evals/<name>` on the job's disk, copied to the bucket every 5 minutes and once at the end. Memento was rerun. `hfjobs/launch.py eval` here gives each file its own folder with `--resume`, so a failed append loses at most the episodes since the last one.
- **Cost / time lost:** about $2.40 of A100 time (the failed run) and about 1 h; L40S cancels cost $0.
- **Lesson:** never point a writer that appends often at a bucket mount. Write locally and copy out. Also, pick `a100-large` when L40S queues for more than 10 minutes.

### S45. Checked: on the outside sets, most of Memento's misses have the answer's words in its notes

- **Date / stage:** Dec 8, after the A100 outside-set run (DECISIONS S91); the user asked whether more SFT on Memento would lift LongMemEval and LoCoMo.
- **Result:** a rough check: is 60% or more of the reference answer's content words anywhere in the final store? LongMemEval-100: Memento fails 62 probes, 47 of them with the words in the store and 15 never stored (base: 54 / 24). LoCoMo cat 1-4: Memento fails 1,078, 577 in the store and 501 never stored (base: 708 / 507). Memento saves about 188 notes per LongMemEval episode (mostly off-topic haystack chat) and searches 2.4 times.
- **Reading:** about half the misses are at lookup or answering, not saving. With that many notes, a word match overstates "in store", so this is an upper bound. The weakest types (temporal 20, multi-session 21, preference 0) need reasoning over several notes, which SFT imitation did not teach in-domain either (Training 25).
- **Lesson:** split outside misses into not saved, not found and found-but-wrong (judge-labelled) before paying for more training.

## Evaluation

### 40. The three-arm dev run hit its time limit with two of three seeds done
- **Date, stage:** Dec 30, lookup v3 and blends (`memext-lk3-81af`).
- **Symptom:** job ended in ERROR at 34 minutes; seed 2 has no results for any arm, and vLLM's log was lost.
- **Root cause:** AI estimate. One model used 17% of the GPU's cache, so three at once were expected to finish in about 20 minutes. They
  didn't speed up enough; the reason was not measured, because the log is copied only at the end.
- **How caught:** the watcher. **Fix:** compared on the two finished seeds, which is why seeds run in order across all arms.
- **Cost:** none beyond the $2.92 planned, but wider intervals. **Lesson:** time one seed before sizing a parallel run.

### 39b. Fixed: search now finds the current value (88.0 to 94.6 on dev)
- **Fix for 39:** lookup v3 (DECISIONS 129) shows 12 notes, counts a key once and compares the query with the key itself. No training.
- **Still open:** answers that see two values and pick the older one, some of them clashes in the data.

### 39. SFT v5 gets the current value wrong more often after a change (91.7 to 81.4)
- **Date, stage:** Dec 30, final test; dev had shown a smaller drop (94.6 to 88.4).
- **Symptom:** "Where do I work these days?" answered with an older or different value.
- **Where it fails:** of SFT v5's 63 misses over 3 runs, 41 had saved the new value but it was not in what the model saw when answering
  (Memento: 10), 16 saw it and picked another, 6 never saved it. In the examples read, the change sits under a second key
  (`location` and `current_location`), so a search shows the wrong one or both.
- **Partly the data, not measured:** the inserted fact can clash with the original conversation's own city or job.
- **How caught:** per-type table, then reading the misses. **Fix:** none yet. Try a change to search or saving first, tuned on dev only.
- **Lesson:** an average up 7 points can hide a type down 10; report both.

### 38. RL v3's 25 steps moved nothing on dev (+0.1), like RL v2
- **Date, stage:** Dec 30, RL v3 (`memgrpo-5d443d`, checkpoint 25), from SFT v5.
- **Symptom:** 86.6 vs 86.5 on dev-plus, 3 seeds each, interval -0.8 to +1.0. Relative dates and sensitive details did not improve;
  current value +0.5 is noise.
- **Likely causes (not tested):** the policy barely moved (KL at most 0.0007) in 25 steps of one conversation each, at twice RL v2's
  learning rate; the starting model already passes 79% of the reward's checks on the training conversations.
- **How caught:** the paired dev comparison planned before launch. **Fix:** RL stops; SFT v5 is the candidate.
- **Cost:** $9.84 with the failed launch and the score. **Lesson:** a 25-step trial answered it for a third of RL v2's $31.40.

### 37. Worked: a stronger teacher on the student's failures gave +6.6 on dev, after self-teaching gave +0.8
- **Date, stage:** Dec 29, SFT v5 (`memsft-8b43f4`, checkpoint 96).
- **What changed from v4:** DeepSeek answered only what Memento failed, wrote the notes too, was asked for short replies, and each "never
  told" row came with a similar answered question. No rows from Memento, half as many rows in all (2,214 vs 4,621).
- **Result:** 86.5 vs 79.9, gate 81.9 (DECISIONS 126). Also three times as many dev questions per conversation type, so the interval is
  narrow enough to read (+4.7 to +8.3).
- **Check before believing it:** the judge's 250-word cut could favor the shorter replies. Judged on full replies the gain is +6.5.
- **Cost:** $16.71, plus about $0.09 for the judge. **Lesson:** train on what the student fails, from a teacher that passes it.

### 36. SFT v4 gains 0.8 on dev, within noise, and misses its gate
- **Date, stage:** Dec 29, gate after SFT v4 (`memsft-3fd0d1`, checkpoint 120).
- **Symptom:** 83.3 vs 82.5, gate 84.5. Relative dates rose from 46 to 72, but user facts fell from 47 to 35, preferences from 63 to 52,
  assistant facts from 55 to 47 (20 dev questions each, so hints only).
- **Root cause (likely, not tested):** the row mix. Stopping and abstaining rows are many, rows that answer a fact from the notes are few;
  "never told" on user facts went from 6 to 14 of 60.
- **How caught:** the gate, set before training. **Fix:** RL not started; reported to the user.
- **Cost:** $13.60 for the stage. **Time lost:** none.
- **Checked after (free, question by question):** 22 of 596 questions flipped up and 19 down (2 of 3 seeds or more); random splits of the
  same six runs give 1 to 9 each way, so the model really changed, in both directions. Relative dates gained 20 passes; facts and
  preferences lost 19. Of the 17 failed runs on fact questions Memento usually passed: 8 "never told", 5 ran out of turns, 4 lost a
  detail. So the "never told" rows explain about half of the fact losses, not all.
- **Bigger cause:** few rows were new. Of 4,621, 1,952 (42%) were already in the SFT v3 set Memento was trained on, 1,090 (24%) serve
  questions it passed 4 times of 4, 1,171 (25%) ones it passed sometimes, and 388 (8%) ones it never passed, half of them dates.
  935 answer rows end in "never told"; 41 answer a fact from an old conversation. The `stop` bucket caused much of it: 330 of its rows
  are "never told" after a missed search. Answers to fact questions had no bucket of their own.
- **Lesson:** before training, count rows by "did the starting model already pass this?" and by question type, and drop rows it was
  already trained on.

### 35. The general-skills check crashed inside the gate job: pyarrow missing in the serving image
- **Date, stage:** Dec 29, gate job `memext-v4gate-f42b`.
- **Symptom:** job ended in ERROR after IFEval; GSM8K, MMLU and BFCL missing. The dev runs were already saved.
- **Root cause:** the new `--regress` option ran the suite in the vLLM image, which has no pyarrow; only the command text was tested.
- **How caught:** job status and the missing rows in the comparison. **Fix:** the launcher installs it, and `--regress` takes a list of
  skills, so only the three missing ones were rerun (`memext-v4skills-cb42`). All four pass.
- **Cost:** $0.51 for the rerun. **Time lost:** about 15 minutes.
- **Lesson:** for a new step in a paid job, import its modules at the start of the job, before the long part.

### 34. Gap: Memento has no dev run, and the last RL's checkpoints were compared on the test split
- **Date / stage:** Dec 29 · evaluation (review of saved runs for the next SFT and RL plan).
- **Symptom:** the failure review could only use test episodes; RL v2 steps 5, 25, 50 and 75 were also scored on test.
- **Root cause:** evals were launched on test by default; no step asked for a dev run first.
- **How caught:** listing the split of every saved run before reading failures.
- **Fix (proposed, not approved):** choose checkpoints and prompts on dev; final score on a new frozen set. Findings
  from test are used as kinds of fault only; no test content enters training data.
- **Cost / time lost:** $0. **Lesson:** keep test for the last run; do error analysis on dev.

### 33. Gap: 110 of 241 proactive and recall failures trace to our questions, labels or scoring, not to the model
- **Date / stage:** Dec 29 · evaluation (eval-rl-v2-75-test, seed 0, causes assigned by reading; dish and date rows by
  code over 3 seeds). Corrects the root causes in Evaluation 25 and 32.
- **Proactive, 95 failed of 169:** ingredient not knowable from the dish name 35; no memory search 20; food knowledge
  20; note shown but ignored 6; graded on the FINAL line only 6; note not found 4; wrong label or strict rule 3; out of
  turns 1.
- **Recall, 146 failed of 319:** graded on the FINAL line only 37; "next Friday" read as the coming Friday 26; never
  saved or detail lost 18; note not found 16; shown but misused 14; wrong date 13; out of turns 11; no search 7; wrong
  label or strict rule 3; other 1.
- **Unconfirmed part:** the 43 "FINAL line only" cases are the reviewer's reading and need a re-judge (about $0.01).
- **"Next Friday":** the key always wants the Friday of the following week. Coming Friday given in 83 of Memento's 130
  misses over 3 seeds (GLM 100, gpt-5-mini 146). Accepting both adds about 1.7 MemScore to Memento, 2.1 to GLM, 3.1 to
  gpt-5-mini, so it does not close the gap.
- **Dishes:** Black Pepper Tofu Stir Fry vs shellfish (oyster sauce in one web recipe) is 58 of 182 failures over 3 seeds.
- **How caught:** reading each failure beside its saved notes and tool output.
- **Fix (proposed, not approved):** show ingredients with options, unambiguous dates plus the weekday, judge the reply
  and not only the FINAL line, no extra-number rule for rubric questions.
- **Cost / time lost:** $0 for the review; RL v2's pool held 200 dish and 153 date probes, so part of its $31.40 trained
  on these faults. **Lesson:** read failures before training on them; check that a person could answer each probe.

### 32. Gap: we read Memento's weak proactive score as a search problem; for food constraints it is not
- **Date / stage:** Dec 29 · evaluation (free read of saved runs).
- **Symptom:** proactive is Memento's weakest category (42.2 judged); a Dec 29 brainstorm explained it as "vector search
  can't connect a dinner request to an allergy".
- **Finding:** seed 0, 119 P1 probes: the constraint note was saved and shown in 119/119; 61 passed, 58 failed. SFT v3:
  also 119/119 shown, 57 passed. Base (lookup v2): saved 87, shown 12, passed 3. With the user's question as the query,
  the original keyword search shows the constraint in 14/119, with stemming 28/119 (embeddings not tested).
- **Root cause:** the option names don't reveal the ingredient, so the probe also tests food knowledge. The preference
  probes differ: there, 20 of 37 failures had no search at all (Evaluation 33).
- **How caught:** tracing tool output per probe. **Cost:** $0.
- **Lesson:** split "found it" from "used it" before choosing what to train.

### 31. Gap: memento as its own search engine (lookup v3) drops the notes old-value and forget questions need
- **Date / stage:** Dec 12, evaluation (DECISIONS 109).
- **Symptom:** judged MemScore 69.1 vs 72.4 on lookup v2, same model and 900 episodes; update -8.5, forget -8.2
  points (paired CIs exclude 0).
- **Root cause:** the reranker saw each note's current text and judged relevance like a person would: an older note
  that a newer one replaced, or a note marked forgotten, looks irrelevant. Those are what "what did I have before?"
  and "what did I ask you to forget?" need. v2's word matching returns them because it doesn't judge.
- **How caught:** per-probe flips against the 72.4 run on seed 0 (41 update and 21 forget probes lost), then the
  saved conversations (El Paso / Brisbane: three searches, only `current_city` each time).
- **Empty picks, broken down (Dec 12, free read of the saved runs):** 1,646 searches over 3 seeds got [], all in
  probes. 529: v2 finds nothing either; 816: v2 finds only distractors on never-told questions and v3 still
  answers right (v3's abstain gain); 166: memento got notes on another search; 71: lost under both; **64 harmful,
  all forget**: the ranker dropped a "forgotten on request" note v2 returns, so memento answered "never told".
  The update loss is the other pattern: 26 of 27 lost value questions had the old value in a current note the
  ranker saw and dropped (DECISIONS 111).
- **Fix:** none shipped; the submission stays on v2. Untested idea: keep v2's hits and let memento add to them.
- **Cost / time:** Modal $1.58, judge $0.01, about 1.5 h including the build.
- **Lesson:** a "smarter" retriever can be worse for an agent trained on a given tool output: it removes evidence
  the agent knew how to use. Measure per category, not just the headline.

### 30. Gap: we reported only outcomes; the action-level view shows RL v2 barely changed the memory calls
- **Date / stage:** Dec 12 · evaluation (the user asked whether tool-call precision/recall matter more for a
  tool-calling fine-tune, and whether that means the RL was wrong).
- **Symptom:** MemScore (answer + memory-file checks) was the only reported number; nothing scored the tool
  calls, though the diagnostics funnel had the parts since Dec 4.
- **Finding (from saved runs, $0, DECISIONS 107):** action correctness (micro-F1) base 78.0 → SFT v3 95.3 →
  Memento 95.2. RL v2 step 75 left the actions where SFT v3 put them (store, search, overwrite equal within
  spread; forget deleted +3). Its +1.0 judged point is in the answers. Memento's own weak actions are update
  (60% leave one current value; 39% keep the old value under a second key, GLM 19%) and forget (75% fully
  deleted, GLM 99%). The lookup is not the limit: its own queries hit 98% when the fact was stored.
- **Root cause:** the reward and the report were outcome-only by design (outcome rewards cannot be gamed by
  making the expected calls), and no one turned the funnel into reported per-model numbers.
- **How caught:** the user's question. **Fix:** `memory_agent/toolmetrics.py` + `reports/toolmetrics/`;
  the leaderboard now shows MemScore and action correctness side by side.
- **Cost / time lost:** $0; about 1.5 hours.
- **Lesson:** for a tool-use fine-tune, report an action-level metric next to the outcome from the first eval;
  RL not wrong, but an action-shaped reward (overwrite in place, delete fully) is the next ablation.

### 29. gpt-oss-120b's third seed was cut at 280 of 300 by a timeout I shortened, and Modal cost ran over the estimate
- **Date / stage:** Dec 8, 9:27 PM PT · evaluation (3-seed outside baselines on Modal, DECISIONS 90).
- **Symptom:** `FunctionTimeoutError ... hit its timeout of 6480s` on gpt-oss-120b (H200); seeds 0 and 1 done
  (2,177 s and 2,112 s), seed 2 stopped at 280/300 episodes. Total Modal spend $17.33 vs the $13–16 quoted.
- **Root cause:** I cut 120b's timeout from 2 h to 1.8 h so the three caps fitted the guard's room, sized on a
  2-episode smoke test (71 s). Real seeds took ~36 min, not my ~20–30 min guess; gpt-oss-20b and Ministral also
  ran ~16–17 min per seed, above my ~10–15 and ~8–10.
- **How caught:** the timeout error in the run log when collecting.
- **Fix (Dec 9):** resumed seed 2 from its 280 saved episodes on the user's go: 20 episodes in 316 s, ~$0.95.
  gpt-oss-120b now has 3 full seeds (60.7 judged / 64.6 code).
- **Cost / time lost:** about $2–2.5 of H200 time on the unfinished seed.
- **Lesson:** size per-seed time from a seed-sized sample (e.g. 20 episodes), not a 2-episode smoke test, before
  cutting a timeout; quote estimates from measured seed times.

### 28. Three outside-baseline evals on Modal returned zero episodes: wrong tool-call setup, no smoke test
- **Date / stage:** Dec 7, 10:56 PM PT · evaluation (DECISIONS 90: gpt-oss-20b and Ministral 3 8B on H100,
  gpt-oss-120b on H200, 3 seeds each, lookup v2 + prompt v2).
- **Symptom:** all three apps "completed", but every seed reported `episodes=0`, `memscore n/a`: 900 of 900
  episodes skipped per model. gpt-oss: HTTP 501 "GptOssToolParser is a stub. Use HarmonyParser for tool
  parsing." Ministral: HTTP 400 "GrammarFactory.get_lark_from_jinja() missing 1 required positional argument:
  'force_tool_names'". My collector then crashed averaging the missing scores; the Mac went offline
  at midnight, so nothing reported for ~a day.
- **Root causes:** (1) in the image's vLLM 0.32, `--tool-call-parser openai` is a stub: gpt-oss tool calls
  go through the Harmony path, not a tool parser flag. (2) Ministral 3's Mistral tokenizer mode with
  auto tool choice hits a version mismatch between vLLM's grammar code and `mistral_common`. (3) I launched
  all 3 seeds without a 1–2 episode smoke test, which I did run for GLM 5.4 on Baseten. (4) eval.py skips a
  failed episode and keeps going, so a run where every call fails still burns the whole timeout (gpt-oss ~14
  min per seed; Ministral failed fast, ~50 s per seed).
- **How caught:** collecting results the next evening (`episodes=0` in each log, `skipped` lines).
- **Fix (Dec 8, l15-sft-v3 9f35e704):** the real cause for gpt-oss: Halo's vLLM image turns the harmony
  pipeline off (`docker/vllm/patches/patch_vllm_source.py`), so the stock `openai` parser is a stub there.
  gpt-oss now serves with Halo's own plugins, as `agent-docs/models/gpt-oss.md` prescribes:
  `--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss`. Ministral 3 8B
  serves from the repo's HF tokenizer and weights (`--tokenizer-mode hf --config-format hf --load-format
  safetensors`), which takes vLLM's legacy Mistral tool path and skips the mistral_common grammar call
  (mistral_common 1.12+ added a required `force_tool_names`; vLLM 0.32 was written against 1.11). eval.py:
  `--fail-fast 8` stops a run whose first 8 episodes all fail and exits non-zero when nothing scored (2 tests).
  Smoke test on the user's "if fixed, run a smoke test" (and "go smoke test"), 2 episodes, seed 0: gpt-oss-20b
  2/2 scored, 14 tool calls/episode, 54 s; Ministral 3 8B 2/2, 39 calls/episode, 20 s; gpt-oss-120b (H200)
  2/2, 35 calls/episode, 71 s. Smoke cost ~$1.72 (Modal meter 207.19 → 208.91).
- **Cost / time lost:** Modal $8.93 by the API meter (198.26 → 207.19; ~$3.4 gpt-oss-20b, ~$0.4 Ministral,
  ~$4.5 gpt-oss-120b on H200), no result. ~1 day before anyone saw it.
- **Lesson:** smoke-test every new serving setup on 1–2 episodes before a multi-seed run, and make an
  eval fail loudly when it scores nothing.

### 25. Gap: after SFT v3, the errors left are proactive constraints, relative dates and conversational recall
- **Date / stage:** Dec 7, L15 SFT v3 eval (test, 3 seeds, lookup v2 + prompt v2, judged).
- **Symptom:** failures over 3 seeds: P1-hard-constraint 190/357 (no better than SFT v2's 192), N10-relative-date
  135/201, N2-forget-delete 126/357, CM-preferences 122/150, CM-implicit_connections 119/150,
  CM-assistant_facts 97/150, CM-user_facts 88/150. Update is nearly solved (U1-current 21/345 wrong, was 121).
- **Root cause (likely):** these need the model to use a memory unprompted or to reason over it (date arithmetic,
  linking facts), which teacher imitation does not teach well; the teachers themselves fail these most often.
- **How caught:** per-nuance failure count over judged.jsonl of the 3 seeds.
- **Fix:** none yet. They are the RL targets (DECISIONS 77).
- **Lesson:** SFT data lifted what the teachers do reliably; the rest needs a reward signal, not more imitation.

### 24. Worked: SFT v3 scores 71.4 judged vs SFT v2's 60.1 on the same setting, and passes the L14 gate
- **Date / stage:** Dec 7, L15 SFT v3 (12,860 rows: 11,038 memory from Mistral Large 3 + gpt-oss-120b teachers,
  1,822 self-distilled general rows; 308 steps on HF h200, 3,099 s, $4.30).
- **Result (test, 3 seeds, lookup v2 + prompt v2, judged / code):** SFT v3 71.4 / 77.6; SFT v2 60.1 / 67.3.
  Per category, v3 vs v2: recall 53.6 vs 39.5, update 86.8 vs 63.9, forget 82.0 vs 67.9, proactive 38.5 vs
  34.1, abstain 96.4 vs 95.0. found_update_abstain_rate 0.005 vs 0.128 (the #75 filter worked). For the
  original setting only: SFT v2 52.9, RL-300 57.7, base 30.7 (not comparable to the lv2 numbers).
- **L14 (vs base, 95% CI):** IFEval -1.3 [-3.3, +0.6] PASS (SFT v2 -3.3 and RL-300 -3.7 FAIL), GSM8K +1.8,
  MMLU +0.1, BFCL +0.5; overall PASS. The 14% self-distilled general rows closed most of the IFEval loss
  (evaluation 20).
- **RL signal:** 55/300 episodes are perfect on all 3 seeds (no GRPO signal); 1 fails everywhere; 89 differ
  across seeds (SFT v2: 21, 2, 66).
- **Cost:** HF $4.30, Modal ~$2 (merge, eval, regress), judge $0.013.
- **Lesson:** more and harder teacher data, best of n per episode, and filtering found-then-abstain rows moved
  every category; the general-row mix fixed the L14 failure without hurting memory.

### 27. Gap: Muse Spark 1.3's re-score cost twice my estimate; the old run's measured cost was on record
- **Date / stage:** Dec 7, outside baselines on lookup v2 + prompt v2 (DECISIONS 79).
- **Symptom:** I quoted ~$13 a seed and capped the run at $15; it spent $13.57 by episode 138 (~$29 a seed).
- **Root cause:** the estimate priced input tokens only (28.6k/episode at $1.25) and dropped Muse's ~11k output
  tokens per episode at $4.25; the old seed's measured spend ($24.59, RESOURCE_ALLOCATION) said ~$25 a seed.
  Lookup v2 also raised input to ~40k per episode (+41%; 23 model calls vs 18).
- **How caught:** the ledger's baseline spend by provider, mid-run; the $15 cap stops it cleanly at ~150 episodes.
- **Fix:** told the user; finishing the seed (~$15 more) waits for their call.
- **Cost:** none past the cap; a half-finished seed if the user stops it.
- **Lesson:** same as evaluation 26, a second time in one evening: start every cost quote from the measured
  spend of the same model, with output tokens, before quoting.

### 26. Gap: I quoted outside-model re-score costs from memory, not from our own records (WRONG figures, corrected Dec 7)
- **Date / stage:** Dec 7, L15 leaderboard, answer to "how about other models?".
- **Symptom:** I said GPT-6 Luna's price "isn't on record; likely $30-60" for 3 seeds, and gpt-5-mini "~$10 for 3
  seeds". Our records say Luna is $0.10/$0.50 per 1M (DECISIONS 25) and its 300-episode run cost ~$1.20
  (RESOURCE_ALLOCATION), so ~$4 for 3 seeds; gpt-5-mini's run cost ~$8-9 (reasoning tokens; ledger by hour,
  Dec 3 00:19-02:08), so ~$28 for 3 seeds.
- **Root cause:** a quick reply estimated from token counts and a guessed price instead of grepping DECISIONS /
  RESOURCE_ALLOCATION and the ledger for the measured cost; reasoning tokens were left out.
- **How caught:** a review asked for Luna's real price before any launch.
- **Fix:** corrected to the user before anything ran; OpenAI ledger reconciled to the console ($79 left).
- **Cost:** none (nothing ran); the user decided on wrong figures for ~1 h.
- **Lesson:** a cost estimate starts from the measured spend of the same model in our ledger and docs; reasoning
  models' output tokens dominate.

### 23. Worked: SFT v2 gains 7 judged points from lookup v2 + prompt v2 alone, no retraining
- **Date / stage:** Dec 7, 12:00 AM PT, L15 baseline for the SFT v3 comparison.
- **Result:** SFT v2 on test, 3 seeds (`eval-sft-v2-lv2-test`): judged MemScore 60.1 (53.0 on the
  original search and prompt v1), code-only 67.3 (59.4). Update 63.9 (41.6), forget 67.9 (61.8),
  proactive 34.1 (24.1), recall 39.5 (40.5), abstain 95.0 (96.8). Found-update abstain rate 0.128
  (102/796), down from 0.178. RL-300 on the original setup is 57.7.
- **How:** `modal/train.py evaluate --lookup v2 --prompt v2` (l15-sft-v3 5ca80b2b), then `rejudge.py`.
- **Cost:** Modal ~$0.80 (3 × ~220 s on H100), judge $0.01.
- **Lesson:** the search tool and the system prompt were worth more than RL-300's training; every
  comparison from here on must name its lookup and prompt.

### 22. Gap: I reported Nebius at $0.0035/episode; it was $0.016 (WRONG figure, corrected Dec 7)
- **Date / stage:** Dec 7, 12:00 AM PT report; caught 6:22 AM PT, L15 teacher data.
- **Symptom:** the midway report said Nebius base episodes cost $0.0035 each and ~$30 of Nebius would be
  left after the planned stages. The user picked "hard rounds, then base retries" for that leftover. In
  fact the base episodes cost $0.0154–0.0163 each, and the cap ($47.30) was reached at 3:59 AM PT
  during the third extra hard round: nothing was left for base retries.
- **Root cause:** my ad-hoc spend sum rounded the running total to 3 decimals on every ledger row
  (`t = round(t + amount, 3)`), so sub-$0.0005 calls added nothing. The guard itself (budget.py and
  teacher_rollout's ledger spend) was right and stopped Nebius at the cap.
- **How caught:** the status check found `budget.py status` at $99.30 of Nebius while my sum said $25.42.
- **Fix:** spend figures in reports come from `budget.py`/`teacher_rollout spend`, or a sum that rounds
  only at the end. Corrected to the user (Dec 7, 6:30 AM PT).
- **Cost / time lost:** $0 overspent; the user decided where a leftover goes that did not exist.
- **Lesson:** never round inside an accumulation; check any $ figure against the guard's own number
  before reporting it.

### 21. Worked: the L14 general-skills check ran end to end in 12 minutes for $1.40
- **Date / stage:** Dec 6, 9:58–10:25 PM PT · **eval** (lane L14, `guardrails/regress.py`,
  `modal/train.py::regress`), Modal H100
- **What:** one container served base, SFT v2 and RL-300 one at a time on the patched vLLM and ran
  IFEval (lm-eval 0.4.13), GSM8K 500, MMLU 1,140 and BFCL v3 simple+multiple 600 on each. A $0.43
  smoke (base, 10 items per skill) proved the parsing and that BFCL replies come back as real
  `tool_calls` (0 written as text) before the $0.97 full run. Each model took ~100 s of scoring after a
  ~2 min vLLM start; the 75-min cap was never near. Item files built in the container hash the same as
  the ones built on the Mac (sha256 match for all three sets). Read-out: `reports/regress/`.
- **Small catches on the way:** `ruff format tests/` reformatted a test file with unrelated work
  in progress (restored from HEAD before committing; run formatters on the paths you changed);
  `budget.py` reads `../.env` relative to the checkout, so a new worktree needed a symlink to the
  main checkout's `.env` (gitignored) before the guard could run.
- **Cost / time:** Modal $1.40 total (API delta 186.34 → 187.74); ~25 min of wall time with the code.
- **Lesson:** a 10-item smoke per skill on the base model is enough to prove a new eval path, and costs
  a third of the full run.

### 20. Gap: SFT costs ~3.5 points of IFEval, and RL does not recover it (fails the L14 gate)
- **Date / stage:** Dec 6, 10:25 PM PT · **eval** (L14 read-out)
- **Symptom:** IFEval prompt-level strict: base 82.6, SFT v2 79.3 (−3.3, CI [−6.5, −0.4], McNemar
  p = 0.044), RL-300 78.9 (−3.7, CI [−6.7, −0.7], p = 0.021). Both fail the 2-point gate. GSM8K,
  MMLU and BFCL pass for both (no CI excludes zero; BFCL and GSM8K are slightly up for RL-300).
- **Root cause (likely, not tested):** SFT v2's data is memory-tool conversations only, with no general
  instruction data, so formatting constraints drift; RL from SFT v2 has only a small KL term (beta 0.01) anchored to SFT, not the base (Training infrastructure 39).
  RL adds only −0.4 on top of SFT.
- **How caught:** the L14 gate (designed to catch this before the judges do). The −2.7 seen on Dec 5
  for RL-300 alone (Training infrastructure 33) is now confirmed on a second run and traced to SFT.
- **Fix:** none yet; options for the user (L14.4): ship RL-300 and disclose the drop, or a general-data
  mix and/or KL in SFT/RL (L15) with this gate rerun. SFT v2 is no safer than RL-300.
- **Cost / time lost:** none beyond the run.
- **Lesson:** check general skills on the first SFT checkpoint, not after RL; the drop was there from SFT.

### 19. Gap: temperature-0 runs move about a point between runs; GSM8K cuts ~3% of replies
- **Date / stage:** Dec 6, 10:25 PM PT · **eval** (L14)
- **Symptom:** (a) same weights, same lm-eval command: IFEval base 82.4 → 82.6 and RL-300 79.7 → 78.9
  between the Dec 5–6 runs (`evals/ifeval-*`) and this one. (b) GSM8K replies hit the 1,024-token cap
  19 / 19 / 15 times (base / SFT v2 / RL-300), each scored wrong.
- **Root cause:** (a) vLLM's batch composition changes the floating-point path, so greedy decoding is
  not bit-repeatable across runs; "one run, deterministic" in the L14 spec is only approximately true.
  (b) the cap was fixed at 1,024 for all skills; some step-by-step answers run longer.
- **How caught:** comparing this run's IFEval with the earlier ones; the summary's `truncated` count.
- **Fix:** reported the drift in the read-out (about ±1 point beyond the CI); truncation hits all
  models alike, so the paired comparison stands. Not rerun.
- **Cost / time lost:** none.
- **Lesson:** a gate near its threshold needs either several runs or a margin for run-to-run noise;
  check truncation counts before reading a math score.

### 18. Gap: one BFCL answer names a function the item doesn't offer
- **Date / stage:** Dec 6, ~10:00 PM PT · **eval** (L14.2, building the BFCL scorer)
- **Symptom:** scoring BFCL's own possible answers through our AST matcher crashed on `simple_363`:
  the answer names `find_closest`, the item's function is `restaurant_search.find_closest`.
- **Root cause:** a namespace dropped in the upstream possible-answer file (revision 61fc0608).
- **How caught:** a self-check that feeds every possible answer through the scorer (should be 600/600).
- **Fix:** the scorer resolves a namespace-less answer to the one function ending in that name, and
  raises if none or several match; test added. Self-check now 600/600.
- **Cost / time lost:** none; ~5 min.
- **Lesson:** run a new scorer on the benchmark's own gold answers before any model run.

### 17. Gap: the lookup plan's guards were set before the metric was understood
- **Date / stage:** Dec 6, ~5:50 PM PT · lookup v2 iteration (branch `lookup-v2`, d55b30aa)
- **Symptom:** every variant that finds more notes broke two guards fixed in the plan: "false-hit"
  (abstain probes whose output holds a `must_exclude` value) +0.5 pt and tokens +15%. Stemming alone
  raised false-hit 29 → 41% and tokens 51 → 65 per search.
- **Root cause:** the false-hit metric measures distractor exposure, not a wrong lookup: for
  "Where does my aunt live?" the stemmed "live" now meets "Sarah's sister lives in Charleston", a note
  the probe was built to tempt the model with. The tool cannot know the note is the wrong person's;
  whether the model borrows it shows only in the live eval's abstain score. The token guard was
  relative to a 51-token baseline, so +14 tokens tripped it.
- **How caught:** reading the abstain cases behind the jump (by the AI, during iteration).
- **Fix:** kept the variants, report both numbers beside found, and flag them for the user and for the
  live eval (abstain score) instead of letting them veto. A coverage filter meant to cut distractors
  (a hit must match >= 30% of the query's IDF) dropped held-out found 84.7 → 71.8, so it was rejected.
- **Cost / time lost:** none; ~10 min.
- **Lesson:** define a guard metric on a few real cases before fixing its threshold; a metric named
  after a failure can be measuring a feature of the data.

### 16. Worked: an offline replay benchmark for the lookup, exact to the recorded tool output
- **Date / stage:** Dec 6, 5:45–6:00 PM PT · lookup v2 (DECISIONS 53), Mac, $0, no model calls
- **What:** `lookup_bench.py` rebuilds 22k probe cases from saved eval runs (the store each probe
  searched, the model's own queries, the gold and wrong values) and reruns `memory_search` under any
  lookup config. Under the original config it reproduced 100% of the recorded tool outputs, so the
  replay is exact. A full variant scan takes ~25 s on CPU.
- **Gap caught on the way:** a new spec file in `splits/` failed `test_frozen_manifests_are_checked`,
  which treats every JSON there as a frozen split manifest; the spec moved to
  `memory-agent/lookup_bench_sets.json`.
- **Limit:** first-order only: a better result can change the model's next query or answer, which only
  the live eval shows.

### 15. Checked: update lookups miss on word mismatch; recall is capped by saving, not lookup
- **Date / stage:** Dec 6, ~4:30–5:00 PM PT · lookup plan (DECISIONS 52), Mac, $0, no model calls
- **What was run:** `diagnose.py` funnel on the saved test runs (seed 0) for base, SFT v2 and GRPO
  300, then a replay of every `memory_search` call in the 600 update probes of SFT v2 and GRPO 300
  against each episode's final store.
- **Result:** recall search misses when saved are 0–1% (the question alone finds the note 99–100%
  of the time), but only 63–64% of recall facts were ever saved: recall is capped by saving, which
  no lookup change can lift. Update: 39% of searches (236 of 600) miss a saved answer, and every
  miss has zero word overlap with the gold note. Queries are tiny and formulaic (38 distinct ones,
  e.g. "work", "city", "car"); ~35% of misses are word forms (work vs works), ~65% different words
  for the same thing (city vs location, lives, moved). Stores are small (16 current notes on
  average, 31 at most). A further 22% of update searches show the answer but fail: the history is
  hard to read, often because the new value was saved under a second key, so two notes are both
  "current".
- **Caveat found:** train and test share probe templates, so a split by data split alone cannot
  catch tuning to the templates; the plan bans hand-written synonym lists for that reason.
- **Cost / time:** $0; ~30 min.

### 14. Gap: trained forgetting does not carry over to long outside histories
- **Date / stage:** Dec 6, 4:45 PM PT · eval (external forget slice, base / SFT v2 / step 300)
- **What happened:** on the LoCoMo forget slice (53 items, after the leak check) every model scores 0
  on forget and leak; on LongMemEval's (40) SFT v2 gets 10.0 / 0 and step 300 7.5 / 5.0. SFT v2
  mostly *answers* right ("ABSTAIN (never told)"), but in 87 of 106 forget/leak probes the value is
  still in its store: over a LoCoMo episode it calls `memory_forget` ~3 times against ~92 saves. On
  our ConvoMem test set the same models forget well (DECISIONS 44).
- **Root cause (likely, untested):** training episodes are short and the forget request is close to
  the fact. Here it comes after ~28k–134k tokens and many saved notes, and on LoCoMo it is prefixed
  with the speaker's name ("Melanie: …"), a format the model never saw.
- **Detected by:** the external forget slice, its purpose.
- **Fix:** none yet; a finding to discuss, not a bug.
- **Lesson:** a skill measured on in-distribution episodes needs an outside test before we claim it.

### 13. A bucket-mount I/O error stopped step 300's forget evals mid-run
- **Date / stage:** Dec 6, 4:27 PM PT · eval (HF Jobs `memext-rl300-40a7`)
- **Symptom:** `eval.py` raised `OSError: [Errno 5] Input/output error` appending to `partial.jsonl` in
  the mounted bucket during the LoCoMo-forget file. The `&&` chain then skipped the LongMemEval-forget
  file, and the job still ended COMPLETED (DONE is written after `;`).
- **Root cause:** a transient write error from the HF bucket mount (other jobs wrote the same bucket
  fine). eval.py does not retry a failed write.
- **Detected by:** the missing `episodes.jsonl` and the traceback in `hf jobs logs`.
- **Fix:** reran the two forget files as `memext-rl300forget-3c36` (18m48s, $0.56).
- **Cost / time lost:** $0.56 and ~25 min.
- **Lesson:** a COMPLETED job is not a finished eval; check every expected `episodes.jsonl`, and
  write DONE only if every run succeeded.

### 13. Gap: recall and update stayed flat through SFT, RL and weight editing
- **Date / stage:** Dec 6, 4:10 PM PT · RL and eval review, after L10.2–L10.3 (#62, #63)
- **Symptom:** judged recall (~41) and update (~43) at GRPO step 300 barely moved from SFT v2,
  while forget and abstain rose (WHAT_BROKE Training infrastructure 34). The L10 blends and
  steering raised the proxy only through search and forget decisions; the `final_answer` kind
  stayed flat for every edit.
- **Hypotheses, most to least likely:** (1) retrieval is the bottleneck: the model searches ~91%
  of the time, but the original exact-ish lookup misses, so the right note never reaches it;
  (2) update is find then overwrite, so a failed find leaves duplicates or stale values; (3)
  over-abstaining (abstain 97.9) was effectively rewarded, so "I don't know" beats a risky
  answer; (4) RL credit is sparse for multi-step chains (search, read, answer) and crisp for
  forget; (5) the SFT data is thin on update chains and hard recalls; (6) 4B capacity, least
  likely.
- **What weight editing showed:** edits only rescale learned behaviour (search and forget more
  or less often); they did not add a skill. The blend and steering results agree.
- **Detected by:** the user reviewing the L10 results against the per-category
  MemScore.
- **Fix:** DECISIONS 51: improve the existing lookup tool (stemming, the key list on a miss), with
  a labelled "improved lookup" row; planned, not run.
- **Cost / time lost:** none.
- **Lesson:** when a category stays flat under every weight change, look at the environment the
  model acts through (tools, harness, prompt) before training more.

### 12. The external report read wrong scores: Unicode line breaks, and judgments in another file
- **Date / stage:** Dec 6, 3:55 PM PT · eval (scoring base's HF run)
- **Symptom:** `build report` crashed on base's LongMemEval `episodes.jsonl` ("Unterminated string")
  and showed 0.0% on every judge-only LoCoMo type after `rejudge.py` had judged them.
- **Root cause:** (1) `str.splitlines()` also splits on U+2028/U+2029, which appear inside
  ShareGPT text, so one JSON line became two. (2) `rejudge.py` writes its judgments to `judged.jsonl`
  beside the run, but `score.report` only read `judged_results` inside `episodes.jsonl` (set only
  when `eval.py` runs with `--judge`).
- **Detected by:** the crash, and a 0.0 next to a judged memscore of 51.2.
- **Fix:** split on "\n" only; read `judged.jsonl` when present; test for both.
- **Cost / time lost:** ~10 min; no wrong number was reported.
- **Lesson:** split JSONL on "\n", never `splitlines()`; when two tools write results, test the reader
  on the second tool's output.

### 11. The last results of an HF Jobs eval never reached the bucket
- **Date / stage:** Dec 6, ~11:58 AM PT · eval (base on HF Jobs, `memext-base-b219`)
- **Symptom:** the job COMPLETED in 43m46s and its log printed all three summaries, but in the
  bucket the LoCoMo-forget run has only `run.json`: no `episodes.jsonl` or `summary.json`, and no
  `vllm.log` or `DONE`. The first two files' results arrived complete.
- **Root cause:** the bucket mount uploads a file after it closes; files closed in the job's last
  seconds were lost when the container exited.
- **Detected by:** listing the bucket when the user asked for status, about 4 h later. The Mac
  that was watching went offline at 12:14–12:31 PM, so nothing was reported.
- **Fix:** the eval job now ends with `sync; sleep 120; ls` (`EVAL_FLUSH_S`); `eval.py` already writes
  `partial.jsonl` per episode. Base's LoCoMo-forget run is redone in the small base-forget job.
- **Cost / time lost:** ~6 min of GPU ($0.18) to redo; about 4 h before anyone looked.
- **Lesson:** a job that writes to a mounted bucket must flush and wait before exiting; check the
  bucket, not the log, for "done".

### 10. Gap: GRPO step 300 exists merged only on the Modal volume, not on Hugging Face
- **Date / stage:** Dec 5, 8:45 PM PT · eval (preparing the external-benchmark HF Jobs run, DECISIONS 46)
- **Symptom:** `grpo-ab-b/merged-300` is not in the HF bucket. `<bucket>/grpo-ab-b/`
  holds only `checkpoint-300/` (a LoRA adapter, r 64, q/v), whose `base_model_name_or_path` is the
  Modal path `/mnt/halo/outputs/sft-v2/merged`. SFT v2 is in the bucket merged
  (`sft-v2/merged/`, two safetensors shards, ~8 GB).
- **Root cause:** `modal/train.py::merge` writes `merged-<step>` to the volume; the bucket sync
  only copies a run's training output, so merged checkpoints never reach HF.
- **Detected by:** `hf buckets ls` while looking up ids for the HF Jobs eval.
- **Fix (Dec 5, 9:50 PM PT, 077a1ae6):** `hfjobs/launch.py eval --lora` serves `sft-v2/merged` with
  vLLM `--enable-lora --max-lora-rank 64` and the `checkpoint-300` adapter as `memory-agent`, so no
  Modal merge or 8 GB copy is needed (DECISIONS 46). Checked by test and a dry run only; nothing has
  been submitted, so serving the adapter on HF is still untested.
- **Cost / time lost:** none.
- **Lesson:** sync every merged checkpoint we may evaluate to the bucket, not only adapters.

### 9. Worked: LongMemEval-S and LoCoMo-10 converted, and an MLX smoke run reads every FINAL line
- **Date / stage:** Dec 5, 8:45 PM PT · eval (DECISIONS 46)
- **What happened:** the cleaned LongMemEval-S file matched every converter assumption (500 items;
  30 `_abs` ids; 32 integer answers, cast to strings). 100 stratified LME episodes (avg ~134k
  history tokens, ~48 sessions) and 20 LoCoMo episodes (1,986 probes, ~28k tokens each) convert in
  1 s; the longest session is ~11.7k estimated tokens, under the 32,768 eval length. A 3-episode
  smoke file (1 LME, 1 LoCoMo cut to 10 probes, 1 hand-made forget episode) ran on the base model
  in MLX 4-bit in 1,105 s for $0: 14 of 14 probes ended in a FINAL line, no crash, 568,905 tokens
  read. Base forgot nothing: both forget probes answered `ABSTAIN (never told)`, not
  `(asked to forget)`, after 166 memory_save calls on the LME episode.
- **Lesson:** an LME episode costs ~370k tokens read on the base model, ~3x its history; budget
  the GPU eval from that, not from the history size.

### 8. GPT-6 Luna: OpenAI's content filter refused one test episode
- **What happened:** one episode (cm-0abb3c3c5b78) came back 400 `invalid_prompt` ("flagged as
  potentially violating our usage policy"); `eval.py` skipped it, so Luna's score is over 299 episodes.
- **Fix:** none needed for a baseline; the table says 299. Not retried, since the same prompt is refused.
- **Lesson:** a provider-side filter can drop test items; report the episode count with every score.

### 7. Gap: the White Circle environment and policy ids were only in an old GRPO config
- **What happened:** the policies were created Dec 4, but their ids were never written to the
  White Circle README; the current GRPO configs only have placeholders. Grading the evals needed a
  search of git history (found in `grpo-main.yaml` at cef3e041).
- **Fix:** the ids are now constants in `wc_grade.py` (DECISIONS 29).
- **Lesson:** when a setup step prints ids, write them where the next user of the setup will look.

### 6. Audit, Dec 5: eval.py could wipe or pay again for finished episodes
- **Date / stage:** Dec 5 · eval, data (paid-job safety audit, no job launched)
- **Symptom:** five ways to lose paid work in `eval.py`, which also runs the teacher:
  - A rerun without `--resume` emptied `partial.jsonl` and overwrote `episodes.jsonl`.
  - A `--resume` after a completed run reran every episode: completion deletes `partial.jsonl`, and
    the resume read nothing else.
  - A line cut short by a kill crashed the resume.
  - A resume with another model, seed or data mixed two runs in one folder.
  - A paid run without `--out` kept nothing on disk, and only provider-wide limits stopped spend.
- **Root cause:** the Dec 4 fix covered the killed-process case only.
- **Detected by:** the audit.
- **Fix:** without `--resume`, a folder with finished episodes is refused unless `--overwrite`; a resume
  reads `partial.jsonl` and `episodes.jsonl`, drops a cut-off last line, and checks `run.json`
  (model, data, seed, limit, endpoint, hint, sampling); a metered run needs `--out`; `--max-spend`
  stops one run at its own cap. Five tests with the heuristic agent.
- **Cost / time lost:** none (found before use).
- **Lesson:** list every way a paid output can be overwritten or recomputed, not only the crash that
  happened last.

### 5b. Audit, Dec 5: the SFT set reached `--out` unchecked
- **Date / stage:** Dec 5 · data (paid-job safety audit)
- **Symptom:** `teacher.py` wrote straight to `--out`; the schema check (#14 under Training
  infrastructure) was a manual command in the docstring.
- **Fix:** rows are written beside the target, checked (one key order, non-empty messages with known
  roles and an assistant turn, tool specs), and only then renamed to `--out`. Tests include the Dec 5
  two-shape file.
- **Lesson:** the check that a handed-over file loads belongs in the code that writes it.

### 4. Worked: judged scores from saved replies for 1.4 cents
- **Date / stage:** Dec 4 · eval
- **What happened:** the user asked for the baselines to be re-scored with the LLM judge so they compare
  directly with trained models. A full rerun would have cost about $45 across three providers. Every
  reply had been saved, so `rejudge.py` sent only the judge-only answers to the OpenRouter judge.
  Cost: $0.014. The ranking held; every score fell 2–8 points.
- **Lesson:** always save raw replies and trajectories with an eval run. Re-scoring is then nearly
  free when the metric changes.

### 3. GPT-5 baseline stopped at its cap after 37 of 300 episodes
- **Date / stage:** Dec 3 · eval
- **Symptom:** the GPT-5 row covers 37 episodes; the run stopped at the $20 baseline earmark.
- **Root cause:** a reasoning model's hidden tokens make it far more expensive per episode than the
  non-reasoning rows the cap was sized from. The cap worked as designed.
- **Fix:** none yet; the row is labelled with its episode count. The $50 OpenAI reserve for final evals
  and judging was not touched, because earmarks are per purpose.
- **Lesson:** price a 3–5 episode pilot per model before setting its cap, especially for reasoning
  models. Per-purpose earmarks kept a cheap row from eating critical budget.

### 2. Long eval runs lost work on budget stops and API errors
- **Date / stage:** Dec 3 · eval
- **Symptom:** a budget-guard stop or a provider error ended a run without keeping the episodes already
  finished.
- **Fix:** keep finished episodes when the guard stops a run (82ae800a); retry API errors and skip an
  episode the API keeps failing (fc0bb84a); parallel episodes with a thread-safe spend meter (ecf0a057).
- **Lesson:** a paid eval loop needs checkpointing per episode and per-item retry/skip, so one bad item
  or a planned stop never costs the whole run.

### 1. IFEval and some checks could not run end to end in the sandbox
- **Date / stage:** Dec 3 · eval
- **Symptom:** the IFEval regression gate was written but could not be run, because Hugging Face is
  blocked from the cloud sandbox.
- **Fix:** commands checked against lm-eval 0.4.13's own code; the real run goes through a local server
  or an HF Jobs run under the budget guard.
- **Lesson:** say plainly which checks were verified by reading code versus by running; schedule the
  real run where the network allows it.

## Infra, credits and accounts

### 14. Checked: the user's HF balance reading was $4.53 lower than Hugging Face's own records
- **Date, stage:** Dec 29, after SFT v4 stage 1.
- **Symptom:** the user read $72.65 at about 7:31 PM; from $90.90 that is $18.25 spent, against our $13.60.
- **Checked (read-only, HF billing API, 7:32 PM):** balance $77.18; usage for Dec 29 is $13.72 = GPU jobs $6.42 (77 minutes) +
  DeepSeek $7.30. $90.90 - $13.72 = $77.18 exactly. No job running, no endpoint, Space or storage charge that day.
- **Root cause:** of the $72.65 reading, unknown (a misread, a temporary hold or a page delay all fit). Our own error was $0.12:
  job startup and rounding to whole minutes are billed ($0.29 more than run time), and DeepSeek cost $0.17 less than metered.
- **Fix:** ledger set to $77.18 left. **Cost:** none. **Time lost:** about 10 minutes.
- **Lesson:** read the balance from `GET /api/settings/billing/credits` and usage from `/api/settings/billing/usage-v2` with the HF token
  before and after each stage, instead of asking for a reading and estimating from run time.

### 13. Gap: the training plan counted on Baseten credit that may not exist
- **Date / stage:** Dec 29 · planning (DECISIONS 121).
- **Symptom:** the plan budgeted up to $5 of Baseten credit; the published platform table says the full $100 is used.
- **Root cause:** the balance came from our own records (about $69 spent), not the provider's console.
- **How caught:** a review compared the plan with the published writeup.
- **Fix:** the plan no longer uses Baseten; gpt-oss-120b would run on Hugging Face instead (about $3, cap $4).
- **Cost / time lost:** $0, nothing had run. **Lesson:** a ledger is not a balance; check the console before planning spend.

### 12. Failure: a merged model was deleted as "unused" when RL-300 was built on it
- **Date / stage:** Dec 13, ~3:40 PM PT · infra & credits (Hugging Face cleanup, DECISIONS 119)
- **Symptom:** `halo-runs/sft-v2/merged` was deleted on the user's go, after the agent told them nobody used
  it. It is the direct base of the RL-300 adapter (`grpo-ab-b/checkpoint-300`).
- **Root cause:** the agent checked what live services load, not what other checkpoints are built from; the
  adapter's `base_model_name_or_path` names `sft-v2/merged`.
- **How caught:** Dec 16, the user asked whether RL-300 could still be rebuilt before its repo was deleted.
- **Fix:** none needed for the weights. Public base + SFT v2 adapter (step 56) + RL adapter (step 300) gave
  exactly RL-300's values on 5 sampled layers, before the RL-300 repo was deleted. A full rebuild was not run.
- **Follow-up (Dec 16, 10 PM PT, models/README.md):** the search for copies was also too narrow. Full SFT v2
  weights were on the Mac all along (`ondevice-models/sft-v2/full/merged`, same hashes as the deleted copy), and
  Modal holds SFT v2 and RL-300 merged. The agent had told the user SFT v2's merged copy was gone and its training
  data was only on the Mac; Modal has that data too. Check the Mac, Hugging Face and Modal before saying "only copy".
- **Cost / time lost:** $0; a few hours of waiting, mostly the Mac going offline during the check.
- **Lesson:** before deleting a merged model, read `base_model_name_or_path` in every adapter kept, and test
  the rebuild first.

### 10. Gap: Mistral's "~$31.25 included allowance" was a misread; the one limit is $100 a month
- **Date / stage:** Dec 7, teacher data and baselines (WHAT_BROKE infra 9's fix was wrong).
- **Symptom:** I set Mistral's guard to a ~$31.25 "included usage" allowance (the console's 80% email at $25 used,
  95% guard). The user's console (8:14 PM PT) shows one limit: "$100 a month, all usage, $29.39 of $100", resetting
  Jan 1.
- **Root cause:** I inferred an allowance size from one warning email ($25 = 80% -> $31.25) without the console page
  that lists the limits; the email likely referred to something else, or a limit since raised.
- **How caught:** the user asked why Mistral was "gone" with a $100 credit and pasted the limits table.
- **Fix:** `budget.py` guards Mistral on $100 at 90% (~$60 usable, 2a99b68c). Ministral 8B (the user's 4:18 PM go)
  now runs.
- **Cost / time lost:** no money; it blocked the user's Ministral 8B eval for ~4 h and the last 144 Mistral hard
  teacher episodes earlier (they ran after the user's go), and made me report Mistral as unusable twice.
- **Lesson:** a limit comes from the console's limits page, not from arithmetic on a warning email; ask the user for
  the page before turning a provider off.
- **Update (Dec 7, 8:28 PM PT), the original reading was right:** Mistral emailed that the org reached 100% of its
  included API usage; API access is paused until Jan 1, 2027 (402 "API budget exhausted"). The console's "$29.39 of
  $100" is a separate monthly limit. On the relaxed guard, Ministral 8B and Mistral Large 3 ran ~5 min and spent
  ~$0.66 (ledger 30.07) before the pause: Ministral seed 0 got 76 of 300 episodes, Large 8, seeds 1-2 none; every
  further call was a 402, skipped, so nothing past the pause was billed. Guard now refuses every Mistral job.
- **Real cost:** Mistral for the rest of the hackathon (no more Mistral teacher data, baselines or judging), and
  no new-setting row for Mistral Large or Ministral. Both runs were stopped and their partial episodes kept.
- **Second lesson:** when the user's console and an earlier provider email disagree, keep the stricter limit until
  the provider confirms which one pauses access; a relaxed guard costs nothing until it costs the account.

### 9. Gap: Mistral says 80% of the org's included usage is used; the ledger says ~$29 of $100
- **Date / stage:** Dec 7, 6:22 AM PT, L15 teacher data (Mistral Large 3 on the 665 hard episodes).
- **Symptom:** the user's Mistral console warned that 80% of the included API usage is used (access
  pauses at 100% until Jan 1, 2027). The ledger shows $16 (reconciled at 11:15 PM PT) + $13.06 since.
- **What we know:** 521 hard episodes ran: 21.9M prompt + 1.33M completion tokens, 11,576 calls. At
  the listed $0.50/$1.50 that is $12.96 (the ledger agrees); at $2/$6 it would be $51.85, which with
  the earlier $16 is ~$68. The model id `mistral-large-2512` is listed by the API as a "release
  candidate", so it may be billed at another rate than the Large 3 price page; or the included usage
  is not $100. Not confirmed: Mistral has no balance API for our key.
- **How caught:** the user's console notice.
- **Fix so far:** the Mistral run was stopped at 6:22 AM PT (521 of 665 kept; `--resume` continues the
  rest). It stays stopped until the user's go. Needed: the console's $ used and what it bills per token.
- **Resolved (6:42 AM PT):** the user's dashboard shows $25 used in all, which matches the listed
  $0.50/$1.50 ($16 before + $13 tallied, less billing lag). The 80% alert is about a separate "included
  API usage" allowance of ~$31.25 ($25 / 0.8), not the $100 credit. Ledger reconciled to $25 used;
  budget.py now guards Mistral on $31.25 at 95%, so ~$4.70 of room is left (the 144 remaining hard
  episodes would need ~$3.60).
- **Nebius too (6:44 AM PT):** the console shows $10 left, i.e. ~$38 spent since 11:15 PM PT where the
  ledger counted $47.30 (cached input billed at full price in our estimate: the ledger over-counts by
  ~20% on gpt-oss teacher runs). Reconciled to $90 used. The user also said Mistral shows $75 left for
  use; the $31.25 allowance guard stays until the 80% notice is explained (conservative).
- **Lesson:** a price page is not a bill, and a credit is not an allowance; for a provider with no
  balance API, check the console after the first ~$1 of a run, not at the end.

### 8. Gap: the L15 plan used ledger balances that were never reconciled to the consoles
- **Date / stage:** Dec 6, 11:15 PM PT, planning the L15 teacher data.
- **Symptom:** the plan said Nebius had ~$28 usable and Mistral ~$77 left; the consoles showed $48 and
  $84. Nebius was understated by ~$10 (by ~$20 of usable room, with the 90% guard), Mistral by ~$7.
- **Root cause:** ledger-only providers are summed from per-call estimates (cached input billed at full
  price; Mistral calls first priced at $2/$6, corrected only partly on Dec 4) and were never checked
  against the consoles after infra 3. The plan also used a $0.0155/episode rate from token counts while
  the console says the v2 re-roll cost ~$0.024/episode.
- **How caught:** the user read both consoles and said the estimates were wrong.
- **Fix:** `budget.py reconcile <provider> --left <usd>` writes one correcting row; Nebius and Mistral
  reconciled. Plans now cite a console figure or say "ledger, unconfirmed". Still unconfirmed: OpenAI,
  Meta, Baseten, HF, White Circle, Nvidia.
- **Cost / time lost:** $0; a too-small data plan and a three-way provider split that wasn't needed,
  ~15 min of the user's time.
- **Lesson:** before any plan that spends a ledger-only credit, ask for the console figure.

### 7. Gap: the first HF eval sizing was over the proposed HF cap
- **Date / stage:** Dec 5, ~10 PM PT · infra & credits (external-benchmark eval on HF Jobs)
- **Symptom:** three l40sx1 jobs (base, SFT v2, step 300) at a 3 h hard timeout each come to $16.20
  worst case, over the $10 HF cap proposed in RESOURCE_ALLOCATION 24. The HF guard passed it
  (113.48 left), so only reading the plan caught it.
- **Root cause:** the timeout was sized for ~2.5x headroom on an estimate made from Mac MLX token
  counts (~370k tokens read per LME episode), not from a GPU run, and checked against the guard,
  not against the per-task cap.
- **Detected by:** comparing the dry-run estimates with RESOURCE_ALLOCATION 24 before submitting.
- **Fix (proposed, waits for the user):** run base alone first with a 2 h stop, then size SFT v2
  and step 300 from base's measured time (DECISIONS 46). Nothing submitted.
- **Cost / time lost:** $0.
- **Lesson:** check a job's estimate against the task's own cap, not only the provider guard, and
  measure one job before sizing the rest.

### 3. Spend ledger versus provider consoles
- **Date / stage:** Dec 3–4 · infra & credits
- **Symptoms:**
  - Mistral: ledger $59.86, console $14.93. A summary also quoted "$77", which no source
    showed.
  - Nebius: the user read "$68 left" against a remembered $150 credit, so it looked like $45 of
    untracked spend; a +$44.67 sync row was added, then undone when the credit turned out to be $100
    and real spend $31.11.
  - Firecrawl: "20,293 spent" was a typo for 2,093 and briefly paused all Firecrawl work.
  - HF: the ledger books each launch's full time cap ($16.50) against about $1.50 of real use.
- **Root cause:** Mistral Large was priced at $2/$6 per 1M tokens while the alias resolved to Large 4
  at $0.70/$2.10, and cached input ($0.07 Mistral, $0.10 Nebius) was billed at full price. The
  Nebius scare came from a wrong credit base, not wrong spend.
- **Fix:** a correcting ledger row for Mistral ($59.86 → $22.76), Nebius credit set to $100 (41b77dad).
  Over-counting was left in place where it errs on the safe side.
- **Lesson:** a ledger that over-counts is safe, one that under-counts is not. Before "syncing" to a
  console number, confirm the credit it is measured against. Price cached tokens, and check which model
  an alias resolves to. Trace every number in a summary to a source.

### 2. Credit amounts kept changing
- **Date / stage:** Dec 1–4 · infra & credits
- **Symptoms:** Modal was planned at $200, then known to be only the free $30 (Dec 3), then $229 landed
  (Dec 4). Baseten was planned at $200, ticked as received when it hadn't arrived, then $100, then
  found to be one $100 pool for Model APIs and sandboxes. Nebius was $150 in the plan and budget.py
  until Dec 4, though the sponsor-routing notes found a $100 code on Dec 2. Firecrawl showed 1,000
  before the coupon applied (11,400 after). Tavily shows 50,000 to the user, while the key's API reports
  a 1,000-credit plan.
- **Root cause:** the competition's Credits page was never in hand; amounts came from memory, partial
  PDFs and chat, and a fact found in one place didn't reach budget.py.
- **Fix:** issue #3 and budget.py are the two places credits live; live usage APIs for Modal,
  OpenRouter, Firecrawl and Tavily; a "credit from" column that says where each number came from.
- **Lesson:** keep one source of truth per credit with its provenance, prefer live balance APIs, and
  push a correction to that source the moment it is learned.

### 1. Keys and IDs that didn't work
- **Date / stage:** Dec 2–4 · infra & credits
- **Symptoms:** an old White Circle key returned 401 and the first environment ID was missing a
  character; `LLAMA_API_KEY` is rejected as invalid, so there is still no Llama baseline; the Hugging
  Face browser login refreshes its token, so jobs needed a fixed write token; the agent may not move
  credentials (copying the cached HF token into `.env` was blocked), so the user ran each key step.
- **Fix:** a one-call check on every new key or ID before it is wired into a config; the user pastes
  keys; `.env` is gitignored and checked by variable name only.
- **Lesson:** verify each credential with one cheap call the moment it arrives, and plan for the human
  to do every credential step.
- **Update (Dec 5):** the Meta key was never invalid. We called the old Llama API host
  (`api.llama.com`, 401), but the key belongs to Meta's Model API at `api.meta.ai/v1`, which lists
  the Muse models (Spark 1.1–1.3, Ember, Wonder) and serves tool calls. Found when the user asked
  "don't I have Meta API?". The fix maps `api.meta.ai` to `meta` in the budget guard (8290150b).
  Cost of the miss: Meta's $100 sat unused for three days, and 18 Muse episodes ran on Baseten
  (about $3) before the move. Lesson: when a key fails, check the provider's current docs for the
  endpoint before calling the key dead.

## Process (agents and the human)

### 21. Gap: stage 1 was started on a misread go
- **Date, stage:** Dec 29, before training.
- **Symptom:** the user: "don't start working. I didn't give a go ahead".
- **Root cause:** an answer about the data source was passed on as approval of the whole stage.
- **How caught:** by the user, minutes later. Only files had been read.
- **Fix:** stopped; work resumed after the explicit go (DECISIONS 123). **Cost:** $0. **Time lost:** minutes.
- **Lesson:** an answer to one question is not a go for the plan. Quote the approving words before spending.

### 20. Gap: an AI-written rule was recorded as the user's
- **Date / stage:** Dec 29 · process (found while planning the next SFT).
- **Symptom:** the plan told the user "no Claude output in training data" was their rule; they said it is not.
- **Root cause:** the AI wrote the rule in PLAN.md on Dec 2. The user reviewed that plan as a whole, and later entries
  turned that into "the user set the rule".
- **How caught:** the user. **Fix:** rule superseded and entries corrected (DECISIONS 122).
- **Cost / time lost:** $0 measured; the rule did limit teacher choices from Dec 2 to Dec 29.
- **Lesson:** credit a rule to the user only with their own words and a date; otherwise mark it as an AI choice.

### 19. Novelty claims made from a quick search did not hold
- **Date / stage:** Dec 29 · process.
- **Symptom:** a brainstorm named "training the organizer and the searcher together" and a KV cache reader as open gaps.
- **Finding:** UMA (arXiv 2602.18493) trains one Qwen3-4B with RL to write, organize, search and answer. Retrieval Layers
  (2612.44477) adds trained retrieval attention to Qwen3-4B (read only through a third-party summary).
- **Root cause:** the claim came before a search for the closest papers. **How caught:** a follow-up literature check.
- **Fix:** a full read of the closest papers comes before any novelty claim. **Cost:** $0.
- **Lesson:** say "I have not found one" until the closest work has been read.

### 18. I ran a paid eval on a ranker design the user never saw (lookup v3, Dec 12)
- **Date / stage:** Dec 12 · process (evaluation design).
- **Symptom:** lookup v3 scored 69.1 vs 72.4; the user asked why the design wasn't put to them first.
- **Root cause:** the user approved the idea ("memento as the search engine") and the Modal spend. I chose
  the details myself without showing them: the ranker saw each note's current text only, not old values; the
  prompt asked for "facts the reply should respect"; an empty pick was allowed. Those choices decided the
  result, and I also over-explained it at first ("it can't see El Paso"): in 26 of 27 lost value questions the
  old value was in a note the ranker could see and chose to drop.
- **How caught:** the user.
- **Cost:** $1.58 Modal, a first result that reads as "the idea fails" when it measured one design, and about
  half an hour of explanations.
- **Fix:** v3.1 is built but not run; its note list, prompt and a real example go to the user first.
- **Lesson:** before any paid eval of a new component, show the user its exact input, prompt and output
  format, with one real example, and wait for their OK on the design, not just the spend.

### 5. Plans drifted from the code
- **Date / stage:** Dec 2–4 · process
- **Symptom:** PLAN.md said the on-device store was SQLite; the code had always used one JSON file per
  user. It surfaced only when the user asked where memory is saved. The spike issue (#39) then found 13
  more gaps (D1–D13), among them no $15 cap on the teacher run, a missing `openrouter-secret`, an
  uncommitted `modal/train.py`, a smoke test costing $8.58 rather than $2–5, and an HF ablation that
  could not start from the SFT model.
- **Fix:** PLAN.md corrected (19a8191c); the spike issue became the sign-off checklist.
- **Lesson:** before a plan is signed off, check each claim against the code. A plan written ahead of
  the code goes stale within a day.

### 4. Choices that were never measured until the user asked
- **Date / stage:** Dec 4 · process, eval
- **Symptom:** BM25 keyword search was picked for good reasons but never measured. When asked, a check
  on the baseline logs showed update searches missing a saved answer 26–50% of the time for most models.
- **Fix:** the memory funnel metric (4e1cddcd), then the A/B in Environment 2.
- **Lesson:** every design choice that sits on the critical path deserves one cheap measurement before
  it is defended.

### 2. Missing source documents
- **Date / stage:** Dec 1–2 · process
- **Symptom:** the first setup pass found no PDFs attached and worked from public sources; the Compute
  PDF's provider table was cut off; the Credits page was never uploaded, so cost plans used guessed
  amounts.
- **Lesson:** list the source documents a plan depends on and flag the missing ones as blockers, rather
  than filling gaps with estimates that later look like facts.

## Tooling and accounts (smaller ones)

- **HF ledger overstated spend almost 3x** (Dec 4): `hfjobs/launch.py` books each launch at its full
  timeout cap, so three GRPO smoke launches showed $16.50 while the HF console showed $5.82 spent ($144.18
  left). Not dangerous (it errs high), but it would have blocked launches early and made every cost
  report wrong. Fixed by a reconciling ledger entry from the console figure. Lesson: book an estimate at
  launch, then reconcile from actual runtime (`hf jobs inspect`) or the console; Modal's live billing API
  matched the console ($221 left).

- **Lint failure hidden by a pipe** (Dec 3): `ruff check | tail` exited 0, so E501 lines were committed.
  Lesson: never pipe a check whose exit code you rely on.
- **Package shadowing** (Dec 4): the `memory-agent/modal/` directory shadows the `modal` package under
  `uv run python`. Workaround: run Modal scripts with the Modal CLI's own interpreter.
- **Provider API rejected `seed`** (Dec 3): one provider returned 422 for the `seed` parameter; reran with
  the seed off. Lesson: probe each provider's parameter support with a one-row call.
- **Recipe path change broke a test, unseen for a few hours** (Dec 13): renaming the SFT config's data file to the
  public name (`train.jsonl`, submission bc6d1bfb) left `test_v3_sft_config_matches_v2_but_the_data` asserting the
  old `train-v3.jsonl`. Root cause: the change was checked with dry runs and downloads, not the test suite. Caught
  when the suite ran for the log-removal commit; fixed there (37d23731). Cost: none; nothing ran on it. Lesson: run
  the tests after any config edit, even a path-only one.

- **memento repo shipped without `memory_agent/data/`** (Dec 30): its new `.gitignore` had `data/`, which also matched
  `memory_agent/data/`, so the first commit (032120f, pushed while private; the user made the repo public at 12:15 PM
  PT) lacked the episode-building code. Local tests passed because the files were on disk. Caught at 12:25 PM PT when
  an edit to `select.py` did not show in `git diff`. Fixed in 56fd8f4: ignore patterns anchored to the root, the 12
  files added; a fresh clone of the public repo then passed 383 tests. Cost: $0, about 10 minutes. Lesson: before
  the first push of a new repo, test a fresh clone, and anchor ignore patterns to the root.
