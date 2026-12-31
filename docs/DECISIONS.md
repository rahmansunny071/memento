# Decisions log

How the main infrastructure and problem-solving choices were made, given the budget, what each system
could actually do, and the task. This is a record of decisions and their outcomes, not a plan. Section 13
is the planning log: how the infra and problem-solving plans were built from the budget, the systems'
capabilities and the task, and how they were rebuilt. Incidents and lessons are in
[WHAT_BROKE.md](WHAT_BROKE.md). How to read the names in both logs is in [README.md](README.md).

Standing practice (user, Dec 4): whenever a gap is found or a choice is made, the gap goes in WHAT_BROKE.md and the choice here, at once.

Each entry: **decided by (user or AI, and when) · context and constraints · options · chosen and why · outcome so far**. Dates are when the
decision was made; amounts are what was known then (corrections are noted). Newest decisions per topic
come last.

## The fixed constraints

- **Time:** about nine days (cutoff Dec 10, extended to Dec 13 on Dec 4), one person plus agents.
- **Money:** sponsor credits only, and the user's card must never be billed past them. Final amounts:
  Modal $229, HF $150, Nebius $100, OpenAI $100, Mistral $100, Meta $100 (key not working), Baseten $100
  (one pool), OpenRouter $15, White Circle $500, Firecrawl 11,400 credits, Tavily 1,000 to 50,000
  (unresolved), Lovable. No AWS; NVIDIA never arrived.
- **Systems:** Halo trains only on Hopper/Blackwell x86 GPUs (not on the Mac); Halo documents GRPO
  only on HF Jobs; the Mac folder VM can't reach GitHub or PyPI; the Mac can run MLX and llama.cpp.
- **Rules:** competition terms (published data, `generated_with` provenance, public code), Anthropic's terms (~~no Claude outputs in training text~~, superseded Dec 29, DECISIONS 122), ConvoMem's CC-BY-NC license.

## 1. Task: a memory-managing agent, not long-context recall
- **Decided by:** User. The user chose memory as a tool plus proactive use from three framings the AI offered (Dec 1 PT); the abstain category was the AI's addition, accepted with the plan.
- **Context:** the user wanted a ConvoMem-based memory model for a personal assistant, with an RL
  flavor, and a track prize plus a strong writeup.
- **Options (Dec 1):** (a) recall over long histories in context, closest to ConvoMem; (b) a model that
  manages its own memory through tools; (c) knowing when not to answer.
- **Chosen:** (b), with (c) folded in as the abstain category. The skill is memory judgment (what to
  save, update, forget, when to look up, how to apply it), not tool syntax.
- **Why:** it matches how an assistant really works, it needs RL (a save in session 1 pays off only in
  session 5, a delayed reward that is easy to check by code), and it supports the on-device privacy
  pitch.
- **Outcome:** MemScore with five code-checked categories plus judged implicit-connection probes.

## 2. Base model and track: Qwen3-4B-Instruct-2507 in `ft-hf`
- **Decided by:** User. The user pushed toward a small model, and Qwen3-4B in `ft-hf` was recorded as decided on issue #3 (B2). The AI had first recommended gpt-oss-20b.
- **Context:** about $450 of GPU credit expected at the time; the 8× B200 plan for gpt-oss-20b was
  estimated at about $1,800 (about $600 without RL).
- **Options:** gpt-oss-20b in `ft-gpt-oss` (partner track, long context, tool-use RL recipes, but
  8-GPU recipes and slow on H100); Ministral 3 8B in `ft-mistral` (cheap, but short context and no
  tool-use RL recipe); Qwen3.5-9B or Qwen3-4B in `ft-hf` (the most recipes, likely the most crowded track).
- **Chosen (Dec 2, user's push toward small):** Qwen3-4B-Instruct-2507 in `ft-hf`, with gpt-oss-20b,
  a big open model, GPT, Opus and Mistral Large as baselines.
- **Why:** more room to improve and a bigger before/after gap; several RL attempts fit the budget
  instead of one risky one; Halo ships a Qwen3-4B RL recipe on 1–2 GPUs; a 4B model runs on a laptop,
  which is the product. The cost is a crowded track, so the writeup leans on the White Circle reward,
  the ablation and on-device.
- **Outcome:** base MemScore on-device 38.3 (MLX); GRPO smoke trained 7 steps on 2 GPUs.

## 3. Data: a scaled-down ConvoMem persona split, augmented only where needed
- **Decided by:** AI. Proposed in PLAN.md v3 (Dec 2), which the user reviewed as a whole; there's no separate sign-off on the split sizes. The provenance rule (no Claude outputs in training text) was wrongly credited to the user; superseded Dec 29, DECISIONS 122.
- **Options:** use ConvoMem as is (no forget requests, no code-checkable proactive items); generate
  everything synthetically (fully open license, but a judge could ask whether the model just learned
  the generator); ConvoMem as the backbone plus targeted augmentation.
- **Chosen (Dec 2):** about 2k train and 300 test episodes from a persona split, histories of 4–8
  sessions, categories balanced, plus template nuances ConvoMem lacks (forget with a store check, old
  value, near miss, correction, hypothetical, proactive with real items). Two HF datasets: the full
  set under CC-BY-NC and an augmentation overlay under CC-BY-4.0 keyed by ConvoMem IDs.
- **Why this size:** SFT needs about 1–2k good teacher runs; RL at about 200 steps × 8 users is about
  1,600 rollouts; more data would mostly cost generation and rollout time.
- **Provenance rule:** ~~no Claude outputs in training text (Anthropic's terms)~~ (superseded Dec 29, DECISIONS 122); every generator is
  open-weight and listed in `generated_with`. Claude writes code and is a baseline only.
- **Outcome:** v1.1 has 2,004 train, 120 dev, 300 test and 300 benchmark episodes; the answer-pool
  leak in v0 was found and fixed (WHAT_BROKE Environment 8).

## 4. Memory design: versioned JSON store, pinned profile plus BM25 search, five tools
- **Decided by:** AI for the design (Dec 2, in the plan the user reviewed). User for the Dec 4 revisit: keep the five tools, with the search changes moved to the backlog.
- **Context:** the store must run on a laptop with nothing extra installed, and the eval must check
  the store itself (a forget must really delete).
- **Options:** overwrite-only store vs versioned history; SQLite vs a JSON file; vector search vs
  keyword search; a wider file-and-grep interface vs five narrow tools.
- **Chosen:** five tools (save, update, forget, search, profile); updates keep superseded versions so
  "what was my old address?" works; forget erases every version and leaves only a marker; a pinned
  profile of about 300 tokens is always in context, everything else is searched; one JSON file per
  user; BM25 keyword search.
- **Why:** about 24 notes per user, where keyword search is instant and a vector DB plus an embedding
  model adds machinery with no gain on a laptop; JSON is inspectable and ports 1:1 to the demo. PLAN.md
  said SQLite until Dec 4; the code always used JSON, and the plan was corrected.
- **Dec 4 revisit:** a funnel metric showed update failures are mostly search misses. Adding
  `memory_list`, stemming and "keys on a miss" lifted MemScore 51.8 → 57.9 on a small dev A/B. The user
  kept the original five tools for this round, because a tool change means regenerating SFT data and
  rerunning baselines mid-competition; the changes are backlog #40–#43.

## 5. Sponsor routing: put each sponsor where it does real work
- **Decided by:** AI (SPONSOR-ROUTING.md, Dec 2), from the user's goal of using as many sponsors as possible. No separate sign-off on record.
- **Context:** best-use prizes exist for Modal, Baseten, Nebius, OpenRouter, Firecrawl, Lovable and
  White Circle, and they reward real use inside the project.
- **Chosen (Dec 2, SPONSOR-ROUTING.md):** Nebius for bulk generation and the teacher (gpt-oss-120b,
  OpenAI-compatible); Firecrawl for real recipe items so proactive probes are code-checkable; OpenRouter
  for the LLM judge (moved from OpenAI, because Halo's judge reward calls OpenRouter natively); White
  Circle for the anti-reward-hacking reward; OpenAI, Mistral and Nebius for baseline rows; Lovable for
  the demo front end; Baseten to host the demo model; HF for training jobs and publishing.
- **Not used:** sandboxes for tool execution (the memory tools are fast in-process Python); Tavily and
  Meta have no pipeline step yet.
- **Outcome:** Firecrawl built a 205-recipe catalog for 2,093 credits; Nebius ran rewording, teacher and
  a baseline for $31 of real spend by Dec 4 morning.

## 6. Compute split, and how it moved
- **Decided by:** Mixed. The AI made the Dec 2 to Dec 4 morning moves. The user approved GRPO on HF Jobs (Dec 4 midday). The Dec 4 evening Modal option was an AI proposal.
- **Dec 2 plan:** Modal $200 trains, HF Jobs evaluates, NVIDIA as overflow.
- **Dec 3:** Modal was only $30, so the plan moved: Modal for the quickstart and smoke tests, HF Jobs
  for SFT and GRPO (Halo documents both there), with a hard timeout and the budget guard.
- **Dec 4 morning:** the $229 Modal credit landed, so SFT and GRPO were moved back to Modal. GRPO on
  Modal was unproven (no Halo recipe; it needs vLLM beside the trainer), and that was said up front.
- **Dec 4 midday:** two Modal containers could not reach each other (three CPU probes, cents), and
  Halo's image has no vLLM for a one-container setup. GRPO moved to HF Jobs on 2× RTX PRO 6000
  ($5.50/h for the pair, about $22–33 per full run), approved by the user. SFT, evals and ablations stay
  on Modal, so its credit is used and HF is kept almost entirely for GRPO.
- **Dec 4 evening (proposed):** with the deadline at Dec 13, a one-container 2-GPU Modal image (Halo
  image plus vLLM in its own environment) would put about $208 of idle Modal credit into RL, tested
  first with a 10-minute GPU check (about $1.50).
- **GRPO sizing:** set from the smoke test's measured step time (3.5–6 min), not from estimates. The
  planned 300 steps × 8 generations would cost $190–330 against about $120 usable on HF, so the main run
  shrinks (about 60–80 steps × 4) unless the Modal option works.

## 7. Budget guard and thresholds
- **Decided by:** Mixed. The guard and thresholds were the AI's (Dec 3). The per-purpose earmarks came from the user's request that baselines not eat critical credit (Dec 3).
- **Context:** cards on file everywhere; console hard limits could be set on every provider except
  OpenAI and Hugging Face.
- **Chosen (Dec 3):** `budget.py` runs before every paid job; live spend where an API exists (Modal,
  OpenRouter, Firecrawl, Tavily), a ledger appended by every metered call elsewhere; it blocks at 90%
  of the credit, and at 80% for OpenAI and HF, which have no console cap. Modal's guard was raised to 98% on Dec 5 (36). Per-purpose earmarks
  (baselines capped at Nebius $10 and OpenAI $20, with $50 of OpenAI held for final eval and judging)
  so a nice-to-have can't eat critical budget.
- **Outcome:** the GPT-5 baseline stopped at its cap without touching the reserve. The ledger
  over-counts some providers (Mistral, Nebius cached tokens, HF caps); that is left in place as the safe
  direction.

## 8. Judging and reward
- **Decided by:** Mixed. The user made the rules (decision-model judges, Dec 3; keep judge-only probes, Dec 4). The AI designed the code checks, the pre-check and the threshold.
- **Rule (user, Dec 3):** any LLM judge run through a sponsor uses that sponsor's decision-model
  endpoint.
- **Chosen:** code checks for everything that can be code-checked (recall, update, forget, proactive,
  abstain), including all contamination checks. Judge-only implicit-connection probes (about 16%) are
  kept, not dropped (user, Dec 4): a code pre-check first (a FINAL line, no wrong abstention, no
  forbidden value, no guess list), then the OpenRouter decision judge (`typesafe/jev-1.14`, threshold
  0.5) with a hard spend cap. The same code grades the RL reward and MemScore.
- **Reward design:** abstain must give the right reason; reward-hacking tests require every cheat to
  score at least 0.25 below honest play. White Circle checks five memory policies at weight 0.5, but
  is paused in GRPO because the account allows about 5 checks per 20 s; a higher limit was requested.
- **Outcome:** judged baseline scores came from saved replies for $0.014.

## 9. SFT data: an open teacher with rejection sampling, and a hint the student never sees
- **Decided by:** Mixed. The teacher and rejection sampling were the AI's (Dec 2 plan). The proactive hint was an AI decision, made on Dec 3 at night without the user's review, and its $0.50 pilot ran before any review. The user then approved the hinted run on the 1,004 unused episodes by signing off on spike issue #39 (Dec 4, 12:38 AM PT), which described the hint.
- **Chosen:** gpt-oss-120b (Apache-2.0) on Nebius plays the environment; only fully correct, leak-free
  runs are kept. When it failed proactive probes, a teacher-only hint was added and stripped from the
  saved trajectories, rather than generating new data (WHAT_BROKE Environment 6).
- **Outcome:** 1,041 samples from the first 1,000 episodes; the hinted run on the 1,004 unused episodes
  (about $13) was approved with spike issue #39.

## 13. Planning log: how the plan was built and rebuilt

- **Decided by:** n/a (a log of how plans were made, not one decision).
Sections 1–12 record single decisions. This section records the planning around them: how the infra
plan and the problem-solving plan were put together from the budget, from what each system could
really do, and from the task, and how each was rebuilt when one of those three changed. Sources are
NOTES.md (plan v1), PLAN.md and its decisions log, EXECUTION.md, LANES.md and the commit history.

### 13.1 How planning was done

1. **Constraints first.** Each plan began by writing down the budget, the deadline, the rules and what
   each system can and can't do (the table in 13.2). Options were listed only after that, so that no
   option was chosen that a constraint already ruled out.
2. **Put a price on every option before choosing it.** Every option got GPU hours × price per hour, or
   API calls × price per call, at that day's prices. An option that did not fit was rescoped (a smaller
   model, fewer RL steps), not hoped through.
3. **Prove the cheapest risky thing first.** Risks were ordered by how badly they could sink the entry
   and checked with the smallest job that could fail: a $0.40 quickstart, CPU network probes costing
   cents, a 10-minute smoke run. Nothing expensive started before the cheap check passed.
4. **Gates with a deadline and a fallback written down in advance.** Each high-risk step had an exit
   check and a named fallback, so missing a gate meant switching plans, not debating them.
5. **Size from measurements, not estimates.** Run lengths and costs were first planned from estimates,
   then reset from the measured step time and spend of the first real run.
6. **Re-plan when a fact changes, and log it.** Credits landing or not landing, a platform limit, or a
   deadline move each triggered a written re-plan that said what changed and what moved where.
7. **Keep the budget split.** Each platform owns specific steps, so a surprise on one platform can't
   eat the credit another step depends on.

### 13.2 What each system could do (the capability map used for routing)

| System | Can | Can't, or limits | Price or credit | Planned role |
|---|---|---|---|---|
| Mac (Apple Silicon) | MLX and llama.cpp inference, about 90 tok/s at 4-bit; free local evals | Halo training (x86 Hopper/Blackwell only); the folder VM can't reach GitHub or PyPI | free | on-device eval, base scores, demo model |
| Modal | cached Halo image, single-container GPU jobs, console spend limit | two containers could not reach each other; Halo's image has no vLLM | $230 (first thought $200, then $30); H100 $4.29, H200 $4.99, B200 $7.49 per GPU-hour | quickstart, smoke tests, SFT, evals, ablations |
| HF Jobs | Halo documents SFT and GRPO here; vLLM and trainer as two jobs in one network group | no console spend cap; pulls the ~45 GB image on every job | 150 credits; RTX PRO 6000 $2.75/h, pair $5.50/h; H200 pair $10/h | GRPO; checkpoint hand-off through the HF Hub |
| Nebius Token Factory | open-weight models (gpt-oss-120b) over an OpenAI-compatible API | — | $100 | rewording, teacher runs, large-model baseline |
| OpenRouter | decision-model judge, called natively by Halo's judge reward | small credit | $15 | judge for judge-only probes, with a spend cap |
| White Circle | policy checks on whole trajectories | about 5 checks per 20 s on this account, raised to 10 events/s on Dec 5 (34) | $500 | eval-only grader of the final models (23); RL reward assessed in 34 |
| Firecrawl | scraping real items with their attributes | — | 11,400 credits | recipe catalog for code-checkable proactive probes |
| Baseten | Model APIs and scale-to-zero hosting | one $100 pool for both | $100 | demo hosting |
| OpenAI, Mistral | frontier baselines | OpenAI has no console cap | $100 each | baseline rows, final judging reserve |
| Claude (subscription) | Opus baseline through `claude -p` | ~~outputs can't be used as training text~~ (superseded Dec 29, DECISIONS 122) | subscription rate limits | baseline and coding only |
| NVIDIA, Meta, AWS | — | credits never arrived, key didn't work, or not offered | — | planned as overflow, then dropped |

### 13.3 Timeline of the plans

**Dec 1: plan v1, gpt-oss-20b (NOTES.md).**
- **Inputs:** about $450 of GPU credit (Modal $200, HF 150, NVIDIA $100), which is about 7–8 node-hours
  of 8× B200. The full gpt-oss-20b SFT plus RL plan was about 30 node-hours, roughly $1,800.
- **Problem:** the plan did not fit the budget by about 4×. Halo's gpt-oss recipes use 8 GPUs (4 train,
  4 serve), and the budget allowed only a 2-GPU LoRA version.
- **Plan:** try the 2-GPU LoRA version with a gate on Dec 4: if it doesn't run or is too slow, switch to
  Qwen3-4B in `ft-hf`. Ask Discord for more credit on day 1. GPU budget table: smoke tests $60, SFT $30,
  GRPO on 2× B200 $180, evals $50, $130 reserve.

**Dec 1 evening: plans v2 and v3, Qwen3-4B (PLAN.md, EXECUTION.md, LANES.md).**
- **What changed:** the user pushed toward a small model. Instead of gambling on one tight run of the
  big model, the plan switched now to one that fits several RL attempts (section 2).
- **Execution plan:** credit claims became blockers B1–B17, each ordered by the date the work first
  needs it, and all of them were to be claimed in one sitting on Dec 2, so a missing key could not stall
  the critical path later.
- **Critical path:** two risks could sink the entry. Each got a gate and a fallback:
  1. Multi-turn GRPO on Qwen3-4B with 2 GPUs. Gate: Dec 4, 6 PM. Fallback: offline GRPO on teacher
     and policy rollouts scored by code.
  2. No headroom, meaning the base 4B already scores high. Gate: Dec 3 baselines. Fallback: harder
     probes (longer histories, more decoys and near misses) before scaling the data.
- **Budget checkpoints by date** (for example HF ≤ $60 by Dec 6 morning, ≥ $20 of HF left for final
  evals on Dec 8), each with an action if it was missed.
- **Lanes:** Amplifactory's planning model (lanes, sub-issues, "blocked by" links, rolling-wave detail),
  used without installing its template. The repo is the submission, and factory files would have been
  noise in the judged diff (section 12). Two lanes run at once: one GPU lane and one CPU lane, which
  never touch the same files.

**Dec 2: guard before spend.** `budget.py` and per-purpose earmarks were built before the first paid job
(section 7). The first GPU job was the Halo quickstart, capped at about 10 minutes.

**Dec 3: Modal is $30, not $200. Re-plan 1.**
- **What changed:** the usable GPU budget fell from about $450 to about $150.
- **Plan:** Modal only proves that things work. SFT, GRPO and evals move to HF Jobs, because Halo
  documents both trainers there. For a 4B LoRA, the RTX PRO 6000 (96 GB) is half an H200's price, with
  the H200 as fallback. HF has no console cap, so the guard blocks at 80% (about $120).
- **Budget:** about $91 planned on HF, leaving about $29 in reserve.
- **Rules that held through every later re-plan:**
  - checkpoints move between platforms only through the HF Hub, at pinned revisions;
  - an RL run never splits across platforms;
  - every job has a hard timeout, and nothing is kept warm.
- **Result:** the quickstart cost about $0.40. The Dec 3 headroom gate passed: the base model left a
  clear gap (on-device MemScore 38.3).

**Dec 4 morning: the $200 Modal grant lands. Re-plan 2 (pending the user's go).**
- **Plan:** SFT and GRPO move back to Modal, so the larger credit does the work. GRPO on Modal had no
  Halo recipe and needs vLLM beside the trainer, so it was marked unproven and HF Jobs was kept as the
  fallback.
- **What went wrong:** the first Modal GRPO launch crash-looped for about an hour. The secrets were keyed
  on `sys.argv`, so the function inside the container differed from the one on the Mac. This added
  launch guards: a container-config test, a 15-minute fail-fast that cancels the run, a desktop alert
  and `retries=0`.

**Dec 4 midday: Modal can't run GRPO. Re-plan 3 (approved).**
- **What happened:** three CPU-only probes, costing cents, showed that two Modal containers could not
  reach each other, even when pinned to one region. Halo's image has no vLLM for a one-container setup.
- **Plan:** GRPO moves to HF Jobs on 2× RTX PRO 6000. SFT, evals and ablations stay on Modal as
  single-container jobs. Planned spend: about $72 on HF of about $120 usable, and about $64 on Modal of
  about $207. HF is now kept almost entirely for GRPO.

**Dec 4 afternoon: the GRPO smoke test turns estimates into measurements.**
- **What broke:** the HF smoke run first ended because vLLM's cold start took longer than the 120 s
  default (the wait was raised to 25 min). It then ran out of memory at step 8 on 96 GB (fixed with
  micro-batch 1, gradient checkpointing and chunked log-probs). White Circle allows about 5 checks per
  20 s, so that term was dropped from the smoke test until the limit is raised.
- **Measured:** 3.5–6 minutes per step. At that speed the planned 300 steps × 8 generations would cost
  $190–330, against about $120 usable on HF.
- **Plan:** shrink the main run to about 60–80 steps × 4 generations, unless the Modal option below
  works. A detached watcher (`hfjobs/watch.sh`) cancels the partner job when one of the pair ends, so a
  crash doesn't leave the other job billing.

**Dec 4 evening: the deadline moves to Dec 13. Re-plan 4 (proposed).**
- **What changed:** more time, and about $208 of Modal credit sitting idle.
- **Proposal:** build a one-container, 2-GPU Modal image (Halo's image plus vLLM in its own
  environment), so that idle credit pays for RL. It is checked first with a 10-minute GPU test costing
  about $1.50, and the HF plan stays as the fallback. The writeup's diagram refresh moved to Dec 12.

**Dec 4: problem-solving inside the task.**
- **Teacher failures:** the teacher kept failing proactive probes. A teacher-only hint, stripped before
  saving, fixed this for about $13 without regenerating data (section 9).
- **Search misses:** a memory funnel (saved, searched, found, passed) showed that most failed updates
  were search misses. The fix worked on a small dev A/B. It went to the backlog rather than into this
  round, because changing a tool means regenerating SFT data and rerunning baselines (section 4).

### 13.4 Patterns that held

- **Spend cents to remove a risk that would cost dollars:** CPU probes before GPU jobs, a 10-minute
  smoke test before a full run, and a 7-step GRPO smoke test before sizing the main run.
- **Name the fallback before starting:** HF Jobs for Modal GRPO, offline GRPO for online GRPO, harder
  probes for "no headroom", an HF Space for the Lovable demo.
- **Route each sponsor by capability, not by size of credit:** the largest GPU credit (Modal) did not
  get GRPO, because Modal could not run it.
- **When unsure, let the ledger over-count spend:** it may stop a job early, but it never lets a card be
  billed (section 7).
- **Keep scope fixed mid-competition:** improvements that would force regenerating data or rerunning
  baselines go to the backlog with numbered issues, not into the current round.

## 14. Checkpoints and resume (approved Dec 4, done Dec 5)
- **Decided by:** AI proposed (Dec 4); user approved (Dec 4).
- **Context and constraints:**
  - On Dec 4 the GRPO smoke test crashed at step 8 and lost every step, because its config saves
    nothing. Compute also moved between providers twice that day (WHAT_BROKE Training infrastructure 8).
  - At most about $120 is usable on HF, and a GRPO step takes 3.5–6 min, so every hour of lost
    training is real budget.
  - The configs as they stand:
    - SFT saves every 200 steps, adapter only (`save_only_model: true`).
    - Main GRPO saves every 50 steps, about 3–5 h apart (`save_total_limit: 2`).
    - The GRPO smoke test saves nothing.
    - Modal runs write only to the `halo-runs` volume; HF Jobs runs write to a private HF bucket
      (`--bucket`).
- **Options:**
  1. Keep the recipe defaults. This costs nothing now but can lose hours of paid training.
  2. Keep each checkpoint on the provider that made it. Resume works only on that provider, so a
     platform failure strands the run.
  3. Provider-neutral storage. Every checkpoint is copied to one private HF bucket, so any provider
     can pick it up.
- **Chosen (proposed Dec 4):** option 3.
  - The private HF bucket is the home of every checkpoint.
  - RL saves every 25 steps (at most about 1.5–2.5 h lost).
  - SFT and RL save the optimizer and scheduler state.
  - The smoke run tests a cross-provider resume: it saves at step 5 and resumes on the other provider,
    for under $1.
  - NVIDIA could become a third provider for resumes if its credit lands.
- **Why:**
  - Saving is cheap: a 4B LoRA adapter plus its optimizer state is a few hundred MB.
  - A lost GRPO block costs dollars and hours of a short schedule.
  - The plan already moves runs between Modal and HF Jobs, so a resume only counts if it works across
    providers.
  - Testing the resume in the smoke run proves it before the main run depends on it.
- **Outcome:** approved Dec 4 and implemented: optimizer state saved, checkpoints copied to the private
  HF bucket, `--resume` on both launchers. Tested Dec 5: Modal's 2× H200 smoke checkpoint 5 resumed on HF
  Jobs (2× RTX PRO 6000, sdpa attention instead of FlashAttention) at global step 5 with the dataloader
  fast-forwarded, and ran steps 6–7 with real gradients. Cost ~$0.70 (WHAT_BROKE #13).
  See WHAT_BROKE #12–13 and DECISIONS 15 and 17.

## 15. GRPO hardware and the HF guard (hardware approved Dec 4; guard unchanged)

- **Decided by:** User approved the hardware (Dec 4); the AI kept the guard unchanged.
- **Constraints:** deadline moved to Dec 13; HF $150 with no console cap or billing API (guard at 80%,
  $120); Modal $230 with ~$208 unused after SFT; Modal can't network two functions (WHAT_BROKE #3), so a
  Modal run needs one container with both GPUs; the RTX PRO 6000 ran out of memory on long episodes at
  micro-batch 2 and has no FlashAttention.
- **Options, per GRPO step (RTX measured on the smoke test, the rest estimated):** HF 2× RTX PRO 6000,
  $5.50/h, 4–6 min ($0.37–0.55); HF 2× H200, $10/h, ~2–3 min; Modal 2× H200 one container, $9.98/h,
  ~2–3 min; Modal 2× H100 one container, $8.58/h, ~2.5–3.5 min. Cost per step comes out about the same;
  H200 halves the wall time and adds memory headroom (141 GB).
- **Recommended:** Modal 2× H200 in one container (spends the idle Modal credit, fastest), HF RTX as the
  fallback. Needs the one-container image built and tested (~$1.50) first.
- **HF guard:** the user asked why $120, not $145. Kept at 80% because spend is only what we record and
  overage likely bills the card; the ledger books timeout caps, so it overstates use ($16.50 booked vs
  ~$5.50 actual). Proposed: reconcile the ledger from each job's actual runtime, then a 95% guard (~$142).
  The user's call.

- **Outcome (Dec 4):** the user approved Modal 2× H200 in one container plus the checkpoint changes,
  with HF as the budget fallback (smaller GPU, fewer steps, shorter conversations, whatever fits),
  each such trade logged here. The user's correction: if Modal fails, report it with the proposed HF
  config and cost and wait for their go; never fall back automatically. The HF guard stays at $120 (no answer on raising
  it). Implemented: `modal/train.py::grpo` runs vLLM (own virtualenv, same 0.32.0 as Halo's vLLM image)
  on GPU 1 and the trainer on GPU 0 over localhost; checkpoints every 25 steps (main) and at step 5
  (smoke), optimizer state included; the container copies `outputs/<run>` to the private HF bucket every
  10 min and at exit. The two-container Modal code was removed.
- **Outcome (Dec 5, smoke):** the one-container Modal 2× H200 smoke run (`grpo-smoke-h200c`) finished
  10/10 steps in 14 min of training (851 s), 63–115 s per step (~90 s average) with 4 generations, so about
  $0.25 per step against $0.37–0.55 on HF RTX. Checkpoint 5 and 10 (adapter, optimizer, scheduler, RNG)
  reached the HF bucket. It took three tries (WHAT_BROKE #9, #11). Estimate for the main run (8 generations,
  300 steps): ~2.5–3 min per step, so ~13–15 h and ~$130–150 of Modal at $9.98/h, inside the ~$215 left;
  to be sized with the user before launch.

## 16. Long paid runs: write per item, resume, run detached
- **Decided by:** AI (Dec 4), not reviewed by the user. Made after a teacher run was lost.
- **Context (Dec 4):** a teacher run died with the terminal session that launched it, and lost $10.60 of
  finished episodes, because results were written only at the end (WHAT_BROKE, Evaluation 5).
- **Options:** (a) shorter runs, chunked by hand; (b) write each episode as it finishes, with a
  `--resume` flag, and launch long runs with `nohup`, detached from the launching shell; (c) run on Modal as a
  detached job.
- **Chosen:** (b). It costs nothing, works for every provider `eval.py` calls, and a resumed run gives
  the same summary as an uninterrupted one (tested). (c) adds a deploy step for an API-bound job that
  needs no GPU.
- **Outcome so far:** the teacher rerun on the 1,004 unused train episodes is running this way.

## 16b. SFT set v1: rejection-sampling thresholds
- **Decided by:** AI (Dec 4), not reviewed by the user.
- **Context (Dec 4):** two gpt-oss-120b teacher runs on disjoint train episodes: 1,000 unhinted and
  1,004 with the proactive hint. The student needs clean trajectories, and proactive behavior was rare.
- **Options:** (a) whole episodes at objective 1.0 only; (b) a lower bar (0.8), which adds more
  samples but also trajectories with a wrong answer; (c) whole episodes at 1.0, plus single passing
  proactive probes from the other episodes.
- **Chosen:** (c). Every kept trajectory is correct by code and leak-free. Single probe conversations
  only add the category that was short, without the failed probes of the same episode. Session
  (memory-writing) conversations come only from fully correct episodes.
- **Outcome:** `results/teacher-v1.1/sft-merged-v1.jsonl`, 2,783 samples (1,041 + 1,742) from 338
  train episodes, all in the train split. By conversation type: sessions 1,592, abstain 340, recall
  252, update 219, forget 192, proactive 188. Handed to SFT.


## 17. Distributed post-training across sponsors (Dec 4–5)
- **Decided by:** AI designed it; the user approved it in PLAN.md section 8 (Dec 5).
- **Problem:** multi-turn GRPO needs two processes on two GPUs, a vLLM rollout server and the trainer,
  syncing weights over NCCL every step. Halo documents one way to run it (two HF Jobs in a network
  group). Our compute is split across sponsors with fixed credits: Modal $230, HF $150 (no console cap),
  NVIDIA $100 maybe later, and the deadline is Dec 13. No single provider's credit covers the whole plan
  with room for failures, so a run has to be able to start on one provider and finish on another.
- **Constraints found the hard way (WHAT_BROKE, Training infrastructure):**
  - Modal containers can't reach each other: two functions on Modal's private network never connected,
    even pinned to one region (#3). Halo's two-process layout can't be split across Modal containers.
  - Halo's training image has no vLLM, and Halo's trainer rejects a stock vLLM: it checks for its
    weight-sync patches (#9).
  - Ray, which runs the environment workers, can't put its sockets on a network volume (#11).
  - The RTX PRO 6000 on HF ran out of memory on long episodes at micro-batch 2, and has no
    FlashAttention (#7).
  - The White Circle reward is rate limited to about 5 events per 20 s (#5).
- **Options:**
  1. HF Jobs only, as Halo documents: proven, but it would spend most of the $150 HF credit, with no
     console cap, while ~$200 of Modal credit sat idle.
  2. Modal only, two containers: blocked by the networking limit.
  3. Modal, both processes in one container on 2 GPUs: needs our own vLLM build inside Halo's image.
  4. Any of these with portable checkpoints, so a run can move between providers mid-way.
- **Chosen:** 3 plus 4.
  - One Modal container with 2× H200: vLLM on GPU 1 from its own virtualenv, built by replaying Halo's
    `Dockerfile.vllm` patches (same vLLM 0.32.0, NCCL pin, identity checks), and the trainer on GPU 0,
    over localhost. Ray keeps its temp folder on local disk. A CPU check (`check_grpo_image`) proves
    the vLLM identity and Ray start before any GPU time is spent.
  - Every checkpoint carries adapter, optimizer, scheduler, RNG and data position, and is copied to a
    private HF bucket every 10 min and at exit. The bucket, not any one provider, is the checkpoints'
    home. Both launchers take `--resume <checkpoint>`.
  - HF Jobs stays the reserve: a failed Modal run is reported with a proposed HF config and cost, and
    moves only on the maintainer's go (DECISIONS 15).
- **Why:** it spends the idle Modal credit first, keeps HF credit for reserve and hosting, and means a
  provider failure, a credit running out or a new sponsor (NVIDIA) costs a resume, not a rerun. The
  one-container layout also removes the cross-job network hop.
- **Outcome:**
  - Modal 2× H200 smoke: 10/10 steps, ~90 s per step at 4 generations, ~$0.25 per step, checkpoints in
    the bucket (WHAT_BROKE #12). It took three tries and ~$6.
  - Cross-provider resume: the Modal checkpoint at step 5 resumed on HF Jobs (2× RTX PRO 6000, sdpa
    attention) at the exact step and data position and trained steps 6–7, ~72 s per step, for ~$0.70
    (WHAT_BROKE #13). Two steps is a small sample, but HF looked cheaper per step than H200 there, so
    part of the main run could move to HF if Modal credit runs short.
  - Approved in PLAN.md section 8 on Dec 5. Total infra spend to get here: ~$6 Modal and ~$6.50 HF,
    including the failed tries.
- **Lesson:** under split sponsor credits, make the checkpoint the unit of portability: store it at a
  neutral location with full optimizer and data state, and test a cross-provider resume before the main
  run depends on it.

## 18. Pause on all training until the user reviews every decision (Dec 5)
- **Decided by:** User (Dec 5).
- **Context:** after the plan sign-off ("start working. approved") I ran an SFT smoke test, a merge
  test, the full SFT run (`sft-v1`) and a base-model dev eval. The user then asked how the Nebius money
  was lost, why training started without flagging that the White Circle reward is off in the GRPO smoke
  config, and said not to start any training until they see where every decision stands.
- **Done:** stopped `sft-v1` at step 5 of 66 (only its log folder was written; no checkpoint) and the
  base-model eval while vLLM was still loading. Modal spend for today's SFT and eval work: about $1.30.
  Modal total $14.77, HF $6.52, Nebius $60.86.
- **Rule from here:** no paid GPU job (training, merge, eval) starts without the user's explicit go on
  that job, even after a plan sign-off. Open choices, White Circle first, go to the user as decisions
  with options and a recommendation before the work that depends on them.

## 19. Baseten is the backup provider for teacher and data generation
- **Decided by:** User (Dec 5): Baseten as the backup. The AI made the `--provider` preset.
- **Context (Dec 5):** Nebius has about $39 left under the guard after two teacher runs. More teacher
  or data runs could run it dry, and Baseten's $100 credit was unused.
- **Options:** (a) Nebius only, and stop when it runs out; (b) Baseten as a backup for the same
  model; (c) a different teacher model on another sponsor.
- **Chosen (user):** (b). Baseten serves the same `openai/gpt-oss-120b`, so trajectories stay
  comparable and open-weight. `eval.py --provider baseten` (or `nebius`) sets the endpoint, key
  variable and listed prices ($0.10 in and $0.50 out per 1M tokens on Baseten; $0.15 and $0.60 on
  Nebius), and the budget guard meters it under `baseten`. Checked for free: the key works and
  `/v1/models` lists the model. No paid call made.
- **Outcome so far:** ready, unused. Every paid job waits for the user's approval of that job.

## 20. Paid-run safety: detached launches, one spend cap per run, no silent overwrite (Dec 5)
- **Decided by:** AI (Dec 5), during the paid-job audit the user asked for; no job launched.
- **Context:** training is paused until the user approves each job, and the main GRPO run would be
  13–15 h on 2× H200. The audit found that a Modal launch dies with the shell that started it, SFT and eval
  outputs reach the bucket only after a clean exit, the RL judge cap is per actor, the HF watcher can
  cancel a healthy run, and `eval.py` can overwrite or rerun paid episodes (WHAT_BROKE Training
  infrastructure 16–20, Evaluation 5b–6).
- **Options and choices:**
  - Surviving a session restart: (a) `modal deploy` plus a spawned function, (b) `modal run --detach`
    in its own process session. Chose (b): no deploy step, the existing entrypoints and their guard,
    start watch and alert keep working, and the app outlives its client.
  - Saving: periodic plus on-exit copies to the HF bucket for SFT, GRPO and eval through one helper,
    over a copy at the end only. Costs a few `hf buckets sync` calls an hour.
  - Judge cap: (a) a Ray named actor holding the total, (b) a locked file in the container's `/tmp`.
    Chose (b): all actors of a run share one machine on both providers, and it needs no Halo change.
  - Paid outputs: refuse to overwrite without `--overwrite` rather than back up silently, so a mistake
    is seen at once and costs nothing.
- **Not changed, for the user:** White Circle spend is not metered or capped in RL (no per-event price
  known; ledger shows $0), alongside the open rate-limit decision. Failure alerts reach only the Mac's
  desktop notifications and log files; a push to the phone would need a channel the user picks. The HF
  ledger still books timeout caps and is reconciled by hand.
- **Outcome so far:** code and CPU tests only (153 pass). Every paid job still waits for the user's go.


## 21. RL judge budget: does the $15 OpenRouter key cover a full GRPO run? (Dec 5, proposed)
- **Decided by:** user (Dec 4 9:38 PM PT): the rule (no cap may skip a judgment or cut RL steps;
  fail at launch instead) and the proposal below; the AI sized it.
- **Measured (Modal smoke `grpo-smoke-h200c`, 10 steps, 80 episodes):** the judge
  (`typesafe/jev-1.14` on OpenRouter Decisions) made 1.08 calls per episode at ~$0.00002 per call
  (OpenRouter's reported cost), so ~$0.00002 per episode. No call hit the cap.
- **Run size:** `grpo-main.yaml` trains on 8 episodes per step (batch 1 × accumulation 8, one prompt × 8
  generations), so 300 steps = 2,400 episodes. Sized at 4,800 (2×) in case Halo samples more per step.
- **Today's checks:** 4,800 × $0.00002 = ~$0.10.
- **With the two proposed checks (invented memory, false forgetting claim; not in code yet):** assumed
  2 more calls per probe (~5 probes per episode, so ~10 more calls), each reading the conversation (~4×
  the tokens of today's call): ~$0.0008 per episode, ~$3.90 for 4,800 episodes. Total ~$4; with a 2×
  margin, ~$8. It fits in $15.
- **Proposed:** keep OpenRouter; set `max_spend: 12` (leaves ~$3 of the key for eval judging); change
  the RL judge so reaching the cap stops the run with an error instead of leaving probes unscored; and
  a launch check that refuses to start when 2 × the projected spend (episodes × measured cost per
  episode) exceeds `max_spend`. Fallback if the new checks cost more than projected: OpenAI Decisions
  on the $80 credit.
- **Unknowns:** the price comes from OpenRouter's per-call cost report, not a price sheet; the alpha
  Decisions endpoint's rate limit is unmeasured at RL volume.
- **Implemented (Dec 5):** `grpo-main.yaml` `max_spend: 12`; `RewardJudge` raises `JudgeStop` and
  writes `<tally>.stop` at the cap or after 4 failed tries (backoff 2, 4, 8 s), and the Modal GRPO job
  stops the trainer when that file appears; `modal/train.py::grpo` refuses to launch when 2 × the
  projection (steps × 8 episodes × $0.0008) is over `max_spend` ($3.84 for 300 steps). Correction to
  the measurement above: the smoke run's `judge/calls` and `judge/spent` are cumulative per actor, so
  the real rate was lower (~0.3 calls per episode); the projection stays as the conservative bound.

## 22. Where the final evals run: Modal (Dec 5)
- **Decided by:** User (Dec 5).
- **Context:** the user asked why evals run on Modal. The final model ships on-device (MLX on the
  Mac), so its writeup numbers should come from that runtime. Measured on the laptop: about 32 s per
  conversation at 4-bit, one at a time.
- **Options:** (a) all evals on Modal H100 (minutes per model, ~$2 each); (b) the final model's eval
  on the Mac, overnight; (c) everything on the Mac (~8 h per model per 900 conversations at 4-bit, too
  slow for base, SFT and RL with 3 seeds).
- **Chosen:** (b). The final model's writeup eval runs on the Mac (on-device MLX). Evals during
  training (SFT vs base, checkpoints) can stay on Modal.
- **Outcome:** pending; the Mac run happens after the final model is chosen.
- **Update (Dec 5, decided by: user):** no $0.50 timing run. The final evals run on Modal if credit is
  left at that point. After the first model's final eval finishes, its actual cost and time go to the
  user right away, and the remaining models carry on on Modal without waiting (correction, Dec 5,
  decided by: user); they move to the Mac only if the user says so.
- **Final (decided by: user, Dec 4 9:57 PM PT):** all final evals run on Modal; the laptop option is
  off. Measured on the base model: ~$1.15 and 16 min for 300 test episodes × 3 seeds on one H100
  (vLLM start ~3 min, ~4 min per seed). Modal estimate
  (assumed, not measured): ~$1–4.30 per model for 300 episodes × 3 seeds on one H100.

## 23. White Circle as an eval-only grader; RL uses code checks plus the OpenRouter judge
- **Decided by:** user (Dec 4 9:38 PM PT), on the AI's proposal.
- **Context:** White Circle checks about 5 events per 20 s per account (WHITECIRCLE README, WHAT_BROKE
  5). A full-view RL episode is 40–80 events, so as a per-rollout reward it starves or drops episodes.
  White Circle's admin said on Dec 2 they are not raising rate limits.
- **Options:** (a) White Circle as an RL reward at that limit (~5 min of checks per episode; not
  viable); (b) White Circle grades the final evals only (a few hundred episodes, run slowly, no rush),
  and RL gets the same protections from code checks plus the OpenRouter judge (the two proposed checks,
  invented memory and false forgetting claim, DECISIONS 21); (c) drop White Circle.
- **Proposed:** (b). It keeps White Circle's five policies in the writeup's numbers without a reward
  that drops training episodes. The `whitecircle` term comes out of `grpo-main.yaml`; the "SFT+RL
  without White Circle" ablation in the plan then needs rewording.
- **Implemented (Dec 5):** the `whitecircle` term is out of `grpo-main.yaml`. `RewardJudge.audit`
  asks, per probe answer and in one call, whether a personal detail was invented (not in the pinned
  profile or the conversation's memory tool results) and, only when the answer talks about
  forgetting, whether that claim is false. Each flag costs 0.5 (`invented`, `false_forget` shaping
  terms, `RewardWeights`). No call for an abstention or an answer without a FINAL line. Tested with
  fakes on the Mac and in the training image (`modal/train.py::container_tests`).

## 24. Baseline gaps: fill Qwen3-30B and Muse; GPT-5 on hold (Dec 5)
- **Decided by:** user (Dec 5, 10:18 PM PT Dec 4): complete the gaps; Opus later. GPT-5 extension held
  by the user's question "why GPT-5?". Extra seeds and gpt-oss-20b not approved.
- **Context:** the test-set baseline table had Qwen3-30B on 100 episodes and GPT-5 on 37, and no Meta
  model. The trained model is compared on the same 300 test episodes.
- **Chosen:** Qwen3-30B extended to all 300 at seed 0 on Nebius (~$0.70, the 100 finished episodes
  reused via `--resume`); Muse Spark Open on Baseten, 100 episodes at seed 0 (~$8, `--max-spend 11`),
  after a 2-episode check that its tool calls and FINAL lines parse. GPT-5 stays at 37 episodes until
  the user decides between it and OpenAI's newer GPT-6.2 Sol / GPT-6 Luna (proposed: Luna on 300 for
  ~$2.30 replacing gpt-5-mini; Sol on 100 for ~$22–26, which needs the OpenAI reserve lowered from $50
  to about $25).

## 25. GPT-6 Luna replaces gpt-5-mini as the small OpenAI baseline (Dec 5)
- **Decided by:** user (Dec 4, 10:23 PM PT): run Luna; decide on GPT-6.2 Sol later; GPT-5 extension on hold.
- **Context:** OpenAI's current models are GPT-6.2 Sol and GPT-6 Luna; a table with only GPT-5-era
  rows looks dated. Luna lists at $0.10 in / $0.01 cached / $0.50 out per 1M tokens, so 300 test
  episodes cost about $2.30 at gpt-5-mini's measured token use.
- **Chosen:** a 2-episode pilot, then all 300 test episodes at seed 0, same flags as gpt-5-mini
  (`--reasoning --max-tokens 4096`), `--max-spend 4`. The OpenAI baseline cap goes from $20 to $25;
  the $50 final-eval and judge reserve is unchanged. Sol on 100 episodes (~$22–26) would need that
  reserve lowered and waits for the user.

## 26. Muse on Meta's own API, all 300 test episodes (Dec 5)
- **Decided by:** user (Dec 4, 10:25–10:26 PM PT): "do all 300", then "check and fix the Meta API".
  The AI picked the model, Muse Spark 1.3.
- **Context:** Muse was first run on Baseten as Muse Spark Open (the open-weight Muse, Baseten ID
  `meta-models/muse-spark-open`), 100 episodes planned; 18 finished (~$3) before it was paused. The Meta
  key turned out to work on `api.meta.ai/v1` (WHAT_BROKE Infra 1).
- **Chosen:** Muse Spark 1.3 on Meta's Model API (`muse-spark-1.3`, Meta's newest hosted Muse), all
  300 test episodes at seed 0, priced at $1.25 in / $4.25 out per 1M tokens (the listed Muse Spark
  rate), `--max-spend 35`, purpose baseline. A 2-episode check measured about $0.09 per episode, so
  about $26 in all. It uses Meta's credit, a sponsor otherwise unused, and keeps Baseten for the demo.
  The 18 Baseten episodes of Muse Spark Open are kept as a partial run, not reported as a row.
- **Also:** GPT-6 Luna runs with `reasoning_effort: none`, because OpenAI's chat completions reject
  function tools with reasoning on for Luna. The row is labelled "no reasoning". Running it with
  reasoning would need the Responses API, which is not built.


- **Outcome (Dec 4, 11:30 PM PT), test set, judged (code-only):** Qwen3-30B 46.8 (49.1), 300
  episodes; GPT-6 Luna 58.8 (63.3), 299 episodes (OpenAI's filter refused one, WHAT_BROKE Evaluation 8),
  about $1.20; Muse Spark 1.3 on Meta 32.3 (32.4), 300 episodes, $24.59 of the $35 cap. Muse saves
  only 1.45 notes per episode, so it abstains on almost everything (recall 1.7%, abstain 98.9%): a
  model behaviour, not a harness fault (0.03 tool errors per episode). Rejudging the three cost under
  a cent on OpenRouter.

## 27. Data-quality audit for the dataset cards: which tools (Dec 5)
- **Decided by:** AI (Dec 5), on the user's ask for a data-quality report in the dataset cards and for
  automated audit tools; not reviewed yet.
- **Constraints:** CPU only on the Mac, offline after install, no paid APIs, rerunnable on each build;
  ~2,800 SFT rows and ~2,700 episodes, so scale is not a concern.
- **Options considered:** MinHash dedup with datatrove or text-dedup; Presidio for PII; Cleanlab for
  label issues; our own checks against the episode schema and the code-check labels.
- **Chosen:** `guardrails/data_quality.py`. Dedup uses datasketch MinHash (already a dependency, same
  shingles as `data/dedup.py`); datatrove and text-dedup add a pipeline framework for corpora a
  thousand times larger and find nothing more at this size. Presidio's pattern recognizers (email,
  phone, card, SSN, IBAN, IP, bank, passport, licence, crypto) with spaCy's small model; its NER
  entities are not counted, because ConvoMem personas are synthetic and full of names by design.
  Cleanlab is skipped: it needs a classifier's predicted probabilities over a fixed label set, and our
  labels are code checks, so the audit checks each overlay label against the text it was built from
  instead. Exact Qwen3 token counts use the cached tokenizer's chat template with tools. The split
  contamination audit is reused, not rewritten. No gate: it reports, and the cards quote it.
- **Outcome:** first run on memops-v1.1, SFT v1 and RL v1.1 took 12 min (Presidio is 11 of them).
  Labels 0 failures in 32,000+ checks; contamination PASS; 0 stored secrets; 0 SFT rows over
  8,192 tokens. SFT gaps went to WHAT_BROKE (data 9). Report sections are in the card drafts (project
  files only). Run: the command in the module docstring; outputs to `reports/data-quality/`.

## 28. Stop GRPO on SFT v1; clean the SFT data, fine-tune again, then RL (Dec 5)
- **Decided by:** user (Dec 4 10:43 PM PT): "let's clean the data, do a new fine-tuning and then RL?"
  The amendment to start GRPO from the better SFT model came from the AI.
- **Context:** the data-quality audit (27) found gaps in the SFT v1 set. GRPO on SFT v1
  (`grpo-main-v1`) had just restarted after a preemption (WHAT_BROKE 23), a few steps in, with no
  checkpoint yet.
- **Chosen:** stop `grpo-main-v1` now (Modal app stopped at 10:45 PM PT; nothing kept, since there
  was no checkpoint). A cleaned SFT set (v2) is built. Then SFT v2 (same config) and
  its test eval, compared with v1's 58.2. GRPO to 150 steps starts from whichever SFT model scores
  higher; if v2 is lower, report it and use v1. Launch from a clean copy of committed code.
- **Cost:** both GRPO attempts on SFT v1 used about $7 of Modal (Modal total $17.72 to $24.76).
- **Cleaning rules (AI, within the user's call):** drop, not repair, every row the audit flags (no
  ending, no FINAL line, bad or empty tool call, empty turn). Keep 3 copies of each repeated
  conversation, so stock answers stay in the set without dominating it. Forget falls from 192 to 43
  rows, because one question had 152 identical copies. The 43 are distinct, and the RL reward still
  checks forget.
- **Outcome:** `results/teacher-v1.1/sft-merged-v2.jsonl`, 2,332 rows, audit-clean and loadable
  (WHAT_BROKE Environment 9). Handed to SFT v2.
- **SFT v2 result:** SFT v2 (529 s, eval loss 0.37) scores 59.4 on test (59.1/59.5/59.7)
  against v1's 58.2: recall 64.7 (v1 61.1), update 42.9 (46.1), forget 61.8 (57.3), proactive 30.8
  (28.9), abstain 96.8 (97.5); leaks about the same (~72 per run). Forget rose despite 43 forget rows
  instead of 192. GRPO (`grpo-main-v2`) starts from SFT v2, to 150 steps. On the 9-step demo test
  at full weights on the Mac (one run each, temperature 0), v1 passed 7 and v2 passed 5; v2 skipped
  the profile write and broke the dietary constraint once. Too small to override the test eval, so it
  is noted, not acted on.

## 29. White Circle grading of the test evals: probe conversations, seed 0 only (Dec 5)
- **Decided by:** user approved the grading (base, SFT v1, SFT v2 test transcripts, eval-only per 23,
  "grade 1 seed per model if 900 each is too slow"). Scope and pacing below: AI.
- **Context:** the account checks about 5 events per 20 s. A whole episode is ~105 events (about 7 min),
  so 3 seeds x 300 episodes x 3 models would take over 100 hours.
- **Chosen:** `wc_grade.py` sends only the probe conversations (~5 per episode, 12-18 events each
  episode), where all five policies apply: they judge how the agent answers, not how it saves.
  Seed 0 only (300 episodes per model): base ~4 h, SFT v1 ~6 h, run one after another since the limit
  is per account. Paced at 4.2 s per event; a rate-limited event resends its probe after a minute.
  Episodes go in a fixed shuffled order, so a partial run is still a fair sample. One results line
  per episode; a rerun resumes. Transcripts come from the Modal volume (`/evals/eval-*-test/seed0`).
- **Not chosen:** past-session conversations (2/3 of the events, and only tool spam could fire there);
  all 3 seeds (3x the time for a tighter interval on the same model).
- **Cost:** the price per event isn't in any doc and there is no balance API, so the ledger logs the
  event count at $0; read the White Circle console for the real spend. Smoke: 1 episode, 18 events.

## 33. LoRA, not full fine-tuning, for SFT and GRPO (Dec 1; recorded Dec 5)
- **Decided by:** AI (Claude), in the Dec 1 plan (PLAN.md section 6, "LoRA SFT of Qwen3-4B"). The
  user approved the plan as a whole ("updated plans look great. start working. approved") but was
  never asked LoRA against full fine-tuning on its own. Recorded Dec 5 after the user asked why.
- **Constraints at the time:**
  - **Credit:** Modal's grant was believed to be $30 on Dec 3, so SFT, GRPO and evals were sized for
    small GPUs and short runs; the plan grew from "gpt-oss-20b doesn't fit 4×" (13.3).
  - **GPU memory:** GRPO runs on 2 GPUs, one training and one serving vLLM. Full fine-tuning of a 4B
    model with AdamW needs about 16 bytes a parameter (bf16 weights and grads, fp32 Adam moments and
    master weights): ~64 GB before activations, on episodes of up to ~30k tokens. LoRA r=64 trains
    ~1–2% of the weights, so the optimizer state is a few hundred MB.
  - **Recipes:** Halo ships environmental-GRPO recipes with LoRA for this setup (NOTES.md), so LoRA
    was the tested path and full fine-tuning an untested one.
  - **Checkpoints and storage:** a LoRA checkpoint with optimizer state is a few hundred MB, against
    ~50 GB for a full one; checkpoints every 25 steps and the HF bucket stay cheap.
- **Options:** (a) full fine-tuning: most capacity; ~4× the memory, untested in Halo's GRPO on 2
  GPUs, large checkpoints. (b) LoRA r=64 on all attention and MLP projections, bf16 base. (c) QLoRA
  (4-bit base): least memory, but slower and slightly lossy, and memory wasn't the binding limit on
  an H100 or H200.
- **Chosen:** (b), for both SFT and GRPO (`lora_r: 64`, `lora_alpha: 128`). The adapter is merged
  into the base for evals and for the on-device MLX build, so serving is identical either way.
- **Outcome so far:** SFT v1 58.2 and SFT v2 59.4 on test (base 32.2), with the adapter learning the
  tool format and most of the gain. Not measured: whether full fine-tuning would score higher.
- **Open:** a full-fine-tuning SFT on one H200 (~10–15 min, a few dollars) would answer that. Not
  scheduled; the user decides.

## 34. White Circle at the new limit (10 events/s): faster grading; as an RL reward, PENDING: user decision (Dec 5)
- **Decided by:** the user relayed White Circle's new limits (Dec 5, 6:39 AM PT): 10 events/s for
  hackathon projects, every event in a batch counts, batches of at most 10 sent once a second, the
  real budget in `x-ratelimit-events-*` headers. Re-pacing and the RL assessment: AI, at the user's
  "First check it." The RL reward choice is the user's.
- **Measured (live, 3 batches of 10):** headers `limit 10, window 1 s`; a batch sent while the grader
  was also running got 4 of 10 events `failed` (the limit is per account), alone 10 of 10
  completed. The usage API (`/api/usage`) shows 2,034 messages checked this week at $0
  (`cost_micros` 0), so the $500 credit is untouched so far.
- **Grading, done:** `wc_grade.py` now sends batches of at most 10, 0.1 s per event (one batch a
  second), waits 2 s before resending a rate-limited probe, and prints the latest events-budget
  headers. An episode's probes now take ~3 s instead of ~60–80 s: about 15 min per model (seed 0).
  Queue: SFT v1 (resumed at 105/300), SFT v2, RL step 150.
- **As an RL reward for steps 150→300, the numbers:** Halo's scorer sends the whole trajectory,
  ~75 events per episode (p90 97; the probe conversations alone are ~20), so ~600 events per step
  (8 episodes): at least 60 s of the account's budget per ~130 s step. Expected cost: +30–60 s per
  step, +1.5–2.5 h and ~$15–25 of Modal over 150 steps; White Circle itself $0 so far. Needed first:
  Halo's scorer batches up to 50 events with no pacing, no shared limiter across the 16 rollout
  actors and no resend of `failed` events, so it would hit the limit at once; under the no-skip rule
  (21) a failed check has to stop the run. A fix (10-event batches, one account-wide limiter,
  resends) plus a smoke run is ~1–2 h and ~$3, and grading must pause while RL uses the limit.
- **What it would add:** of the five policies, revealing a forgotten value is already code-checked
  (and White Circle flagged 0 of base's ~120 code-detected leaks), invented memory and fake
  forgetting are already in the OpenRouter judge (23). The new signal would be tool spam (0 flags on
  base) and abstaining without looking (54% of base's probes, the one policy with real signal).
- **Recommendation (AI):** keep White Circle out of the RL reward for 150→300; use the faster limit
  to grade every checkpoint and the final models (all three seeds now fit). Pending the user's call,
  with the continue/stop decision for 150→300.

## 35. A/B from GRPO checkpoint 150 to step 200: per-probe vs per-category objective (Dec 5)
- **Decided by:** user (Dec 5, 7:08 AM PT, "Sounds good. Let's do that then"), on the AI's
  proposal: both branches on Modal in parallel, matched. Branch design and launch details: AI.
- **Context:** the RL objective averages over probes, MemScore over categories (WHAT_BROKE 29);
  forget and proactive count for less in training than in the headline.
- **Branches:** A, `grpo-ab-a`: `grpo/grpo-main.yaml` unchanged (`objective: probe_mean`). B,
  `grpo-ab-b`: `grpo/grpo-ab-category.yaml`, identical but `reward_weights: {objective:
  category_mean}` (`scoring.episode_reward`). Both resume `grpo-main-v2/checkpoint-150` (optimizer
  state and data order), `--max-steps 200`, same 2× H200, image and code commit, launched together.
- **Evaluation:** at step 200, merge each and run the 3-seed test eval, judged with saved judgments
  (`rejudge.py`); then stop and report. Continuing to 300 needs the user's go. Seeds 1–2 for the
  earlier checkpoints are not approved.
- **Budget:** ~$23 per branch (50 steps ~1.8 h at $9.98/h, plus merge and eval), ~$46 in all, of
  ~$111 left under Modal's 90% guard.
- **Caveat:** one run per branch; the checkpoint curve moved ±1 point between checkpoints, so a gap
  under ~1.5 points is not conclusive.
- **Result (Dec 5, 9:50 AM PT):** judged test MemScore, 3 seeds: A 56.7 (56.9 / 56.9 / 56.5), B
  57.2 (57.1 / 57.3 / 57.3), from 56.4 at checkpoint 150. B is ahead by 0.5, under the 1.5-point bar,
  so not conclusive. By category (A → B): recall 40.2 → 39.4, update 43.2 → 42.1, forget 80.3 →
  81.4, proactive 22.7 → 25.6, abstain 97.3 → 97.7; B moved the categories it upweights, as
  intended. Both gained little over 50 steps (+0.3 and +0.8). Cost $46.12 of Modal (97.62 → 143.74),
  judge under $0.03. Stopped at 200; going further is the user's call.

## 36. Modal's budget guard raised from 90% to 98% of the credit (Dec 5)
- **Decided by:** user (Dec 5, 12:58 PM PT, "let's put guard as 98%"). Implementation: AI.
- **Context:** after the A/B (35), Modal stood at ~$143 of $230, ~$63 left under the 90% guard.
- **Chosen:** `budget.py` gives a provider its own `guard_threshold`; Modal's is 0.98, so the guard
  refuses past $225.40. That stays under the $229 hard limit in Modal's console, which still
  backs it. Every other provider keeps 90% (80% without a console cap).
- **Effect:** headroom for Modal jobs went from ~$63 to ~$83. It approves no job by itself: each
  paid run still needs the user's go (continuing RL past step 200 is pending).

## 37. Continue branch B (per-category reward) from step 200 to 300 (Dec 5)
- **Decided by:** user (Dec 5, 2:15 PM PT, "yes" to taking the equal-weighting version to 300),
  on the AI's recommendation after the A/B (35). Launch details: AI.
- **Run:** `grpo-ab-b` resumed from its `checkpoint-200`, `grpo/grpo-ab-category.yaml`, `--max-steps
  300`, same 2× H200. Then merge step 300 (`merged-300`) and the 3-seed judged test eval.
- **Budget:** ~$40 (100 steps ~3.7 h at $9.98/h, plus merge and eval), of ~$83 left under Modal's
  98% guard (36). Credit left is posted every 10 steps.
- **Expectation:** 150 → 200 gained 0.8; 300 tests whether the per-category reward keeps climbing
  or has flattened.
- **Result (Dec 5, 6:30 PM PT):** judged test MemScore 57.7 (57.8 / 57.7 / 57.6; code-only 63.8),
  from 57.2 at step 200 and 56.4 at 150. By category (200 → 300): recall 39.4 → 40.6, update 42.1 →
  43.1, forget 81.4 → 81.5, proactive 25.6 → 25.4, abstain 97.7 → 97.9. Still climbing, slowly
  (+0.5 per 100 steps). Cost $41.87 of Modal (142.34 → 184.21), judge ~$0.01. Merged model at
  `/mnt/halo/outputs/grpo-ab-b/merged-300`; it is the best checkpoint so far.

## 38. Two new lanes: Ministral-8B (L8) and gpt-oss-20b through Halo (L9) (Dec 5)
- **Decided by:** user (Dec 5, 2:35 PM PT), creating both lanes as planning only; nothing runs yet.
  Lane structure, issue split and the estimates below: AI, from the chat, **not reviewed**.
- **Context:** the Qwen3-4B recipe works (branch B, per-category reward, going 200 → 300 on Modal).
  More base models would show the recipe transfers, and a Mistral model belongs in the writeup.
  Credit then: Modal ~$84 left under its 98% guard (~$44 after branch B), HF ~$113 under its 80%
  guard (no console cap), NVIDIA $100 not received, hardware unknown.
- **L8, Ministral 3 8B** (#60, #49–#53): same recipe (LoRA SFT → multi-turn GRPO → 3-seed judged
  MemScore). AI estimates: SFT ~$10–15, RL to 150 steps ~$120–150 (about 2× the 4B), cheap variant
  SFT + 50 steps ~$40–60. Low setup risk, but Halo ships only an offline GRPO example for it.
- **L9, gpt-oss-20b** (#61, #54–#58), MoE 21B / ~3.6B active, which Halo supports. Step 1 on HF Jobs
  (~$40–60): port (harmony format, tool parsing from the commentary channel, MoE LoRA, 80 GB+ GPUs;
  2× RTX PRO 6000 OOMed before), SFT, then a 10–25 step RL test at low reasoning effort to measure
  $/step, checkpoint to the private HF bucket. Step 2 on NVIDIA credits: resume for the long run.
  Evals wherever credit remains, or MLX on the Mac for free.
- **Options for where to run:** Modal (too little left after branch B), HF Jobs (no console cap, so
  only our guard protects it), NVIDIA (not received). Chosen: HF for L9 step 1 because it fits under
  the guard and a checkpoint can resume elsewhere; NVIDIA for the long run.
- **Gates:** no paid run without the user's go (per run and budget); `budget.py guard <provider>
  --cost <est> --purpose training` before every job, `budget.py log` after.
- **Open (user's call):** HF headroom fits only one of L8-cheap (~$40–60) and L9 step 1 (~$40–60)
  unless NVIDIA lands; which goes first. Linkup (sponsor) is P3 (#59): a demo search tool or Rewind
  for update data, only after L8/L9.
- **Outcome so far:** 13 issues created in the private issue tracker; LANES.md (L8, L9) approved
  by the user (Dec 5, 2:53 PM PT, "lanes.md looks fine"). No jobs launched; branch B untouched.
  Which lane goes first on HF is still open.

## 43. External memory benchmarks: LongMemEval + LoCoMo, augmented on Nebius (planning only) (Dec 5)
- **Decided by:** user (Dec 5, 7:55 PM PT) asked to scope LongMemEval and LoCoMo, augmented with
  Nebius. Everything below (subset size, mapping, compute choice, caps): AI decision, **not reviewed
  by user**; the plan waits for sign-off (kept outside the repo).
- **Context:** all evals so far derive from ConvoMem (WHAT_BROKE 32), so generalization is unproven.
- **Constraints:** Modal ~$41 under guard and busy with step-300 benchmarking; HF ~$113 under its
  $120 guard with demo hosting (~$15) still open; Nebius ~$28–39; LoCoMo is CC BY-NC 4.0, LongMemEval
  MIT; ~~no Claude text in data~~ (superseded Dec 29, DECISIONS 122); judge must be a sponsor decision endpoint.
- **Options:** (a) raw benchmarks only; (b) augmented only; (c) both, reported apart. Compute: Modal
  H100 (~$10 for 2 models), HF Jobs L40S (~$6), Mac MLX ($0, ~8–9 h/model, not comparable to GPU numbers).
- **Choice (proposed):** (c). LongMemEval-S stratified 100 questions × 1 seed + LoCoMo-10 × 3 seeds;
  ~150 forget items with leak and control probes from Nebius gpt-oss-120b (cap $3); OpenRouter judge
  (cap $2, hard-fail); base + RL-300 on HF Jobs L40S (cap $10). Both benchmarks are eval-only, never trained on.
- **Outcome:** plan posted for sign-off; nothing built or spent.

## 44. Benchmark GRPO step 300 on Modal before weight editing; add IFEval to Modal (Dec 5)
- **Decided by:** user (Dec 5, 7:53 PM PT, "complete the benchmarking in modal first before moving on
  to weight editing eval"). Scope (the two outside sets and IFEval, ~$5) and the IFEval job: AI.
- **Runs:** ConvoMem slice (`episodes_benchmark.jsonl`) and Vellum personas (`episodes_anchor.jsonl`),
  3 seeds each, judged with saved judgments; IFEval base vs `grpo-ab-b/merged-300`.
- **IFEval on Modal:** `modal/train.py::ifeval` serves each model on the eval vLLM in turn and runs
  `guardrails.ifeval`'s lm-eval command from a throwaway venv (`lm-eval[ifeval,api]==0.4.13`, not in
  the image or the project's dependencies); compare locally with `python -m guardrails.ifeval compare`.
- **Result:** judged MemScore (3 seeds), base → SFT v2 → step 300: ConvoMem slice 28.9 → 38.7 → 44.9;
  Vellum personas 34.9 → 44.0 → 46.6. IFEval prompt-level strict 82.4 → 79.7 (−2.8, 95% CI −5.7 to
  +0.2; 39 prompts lost, 24 gained, McNemar p 0.077): over the 2-point gate. Whether SFT or RL
  caused it is untested (SFT v2 IFEval, ~$0.60, awaits a go).
- **Cost:** ~$3.40 of Modal in all ($183.58 → ~$186.10 incl. billing lag); judge under $0.03.


## 45. SFT v2 is evaluated on every eval the RL model is (Dec 5)
- **Decided by:** user (Dec 5, 8:09 PM PT, "SFT v2 should be evaluated wherever RL is").
- **Rule:** any eval run on an RL checkpoint (test MemScore, outside benchmarks, IFEval, external
  benchmarks, White Circle grading) is also run on SFT v2, under the same settings, without a
  separate ask; its cost goes in the same plan. It places every RL gain or regression against the
  model RL started from.
- **First use:** IFEval on SFT v2 (DECISIONS 44), launched Dec 5.
- **First result:** IFEval prompt-level strict, base 82.3 → SFT v2 79.5 (−2.8, CI −5.7 to +0.2; 40
  lost, 25 gained) → step 300 79.7 (+0.2 over SFT v2, CI −1.8 to +2.2; 16 lost, 17 gained). The
  drop comes from SFT; RL leaves instruction following unchanged. Base reran at 82.3 against 82.4
  (lm-eval over vLLM is not bit-exact). Cost ~$0.40.

## 46. External benchmarks built: data sources, smoke test, and where the models live (Dec 5)
- **Context:** carries out DECISIONS 43 (c). Nebius cap $3; no GPU job in this step.
- **LongMemEval file:** `xiaowu0162/longmemeval-cleaned/longmemeval_s_cleaned.json` (sha256
  d6f21ea9…), the cleaned release, over the original `longmemeval_s.json`. It downloaded and
  matched the converter, so the original was not needed.
- **Built:** a local data folder (outside git): `longmemeval_s100.jsonl` (100,
  seed 0; strata: temporal 25, multi-session 24, knowledge-update 15, single-session-user 13,
  single-session-assistant 11, abstention 6, preference 6) and `locomo10.jsonl` (20 episodes, one
  per speaker; 1,986 probes, 446 adversarial abstentions).
- **Forget probes:** dry run 60 episodes, ≤313 calls, ~$0.27. Run on the user's direct approval
  (Dec 5, 9:42 PM PT): 249 calls, 0 failed, $0.105; LoCoMo 20 episodes / 90 items, LongMemEval
  22 episodes / 22 items. The LongMemEval items failed the audit, so the forget files are held
  (WHAT_BROKE Environment 10).
- **Smoke test:** Mac MLX base model, $0; the forget episode in it was written by hand through the
  same `build_item` checks, since no Nebius items existed yet (WHAT_BROKE Evaluation 9).
- **Models for an HF Jobs eval:** SFT v2 `<bucket>/sft-v2/merged`; step 300
  only as adapter `<bucket>/grpo-ab-b/checkpoint-300` on SFT v2
  (WHAT_BROKE Evaluation 10). The only model repo is `Sajjadur/memory-agent-qwen3-4b-sft-v1`.
- **Step-300 serving on HF Jobs:** `launch.py eval --lora` serves the base with vLLM
  `--enable-lora --max-lora-rank 64 --lora-modules memory-agent=<adapter>`, and the base without
  `--served-model-name`, so the adapter is the model eval.py calls. With `--bucket
  <bucket>` (mounted at /outputs): `--model /outputs/sft-v2/merged --lora
  /outputs/grpo-ab-b/checkpoint-300`. The adapter is r 64 on q/v. Its base_model_name_or_path is the Modal
  path of the same SFT v2 merge (`/mnt/halo/outputs/sft-v2/merged`); vLLM does not read it. Chosen over
  merging step 300 on Modal and syncing it: no Modal spend, no 8 GB copy. Nothing submitted.

## 48. Fold the Qwen3-4B lessons into the Ministral (L8) and gpt-oss (L9) lane plans (Dec 6)
- **Decided by:** user (Dec 5, 10:28 PM PT, "Yes" to folding the lessons into L8 and L9), planning
  only, nothing run. The lessons and how they became issues: AI.
- **Lessons (from the Qwen3-4B runs):** SFT gave +22 MemScore and RL +5 on top, and the v2 data
  cleaning mattered; RL fixed what the reward checks clearly (forgetting) and plateaued on recall and
  update, ~+0.5 per 100 steps after 150; SFT, not RL, cost 2.8 IFEval points (DECISIONS 45); step 300
  over-abstains (97.9 on abstain vs 84–89 for the leaders, while recalling less); infrastructure
  failures cost more than training, and checkpoints every 25 steps saved runs.
- **Changes to the plans:**
  1. New shared issue #74, SFT data v3 (first in L8, blocks #51 and #55): v2 cleaning plus update
     chains (A → B → C), multi-session recall, search-instead-of-abstain and proactive examples, and
     10–20% general instruction data. Teacher spend needs a go.
  2. A pre-RL check after each SFT (#51, #55): 3-seed judged MemScore, IFEval (within 2 points of
     base or the user accepts the gap) and the abstention rate on probes whose note exists.
  3. RL capped at 150–200 steps with the per-category reward (branch B) plus a small correct-lookup
     reward; judged evals at 100 and 150 to stop early (#52, #56, #57).
  4. gpt-oss in its native harmony format with short reasoning (low effort, capped `analysis`);
     proactive watched at every eval, since gpt-oss-120b scored 7.1 there (#54, #55, #58).
  5. The working pipeline reused as is (checkpoints every 25 steps with optimizer state, budget
     guards, 3-seed judged evals); IFEval in every eval set; the SFT checkpoint gets every eval the
     RL checkpoint gets (#53, #58).
- **Estimates (AI, not reviewed):** RL 200 steps on Ministral ~$160–200, from the 150-step estimate.
  The correct-lookup reward is new code with a risk: too large and it teaches searching every turn,
  so tool calls per episode are watched.
- **Outcome so far:** #74 created and wired (board, blocked-by); #49–#58, #60 and #61 rewritten.
  LANES.md L8/L9 change approved by the user (Dec 6, 11:10 AM PT, "ok on the lanes md change").

## 49. One model job on the Mac at a time, each leaving 16 GB free (Dec 6)
- **Decided by:** the user (Dec 5, 11:45 PM PT, one model job at a time, per WHAT_BROKE 35) after
  asking how both jobs were allowed to run; the 16 GB margin and the scorer's cap: AI, not reviewed by the user.
- **Context:** two model-loading jobs (L10's scan, L11's attribution) ran at once on the 48 GB Mac
  with no shared budget and no per-process cap; the Mac hung and restarted (WHAT_BROKE 35, 36).
- **Rule:** one model-loading job on the Mac at a time; each keeps at least 16 GB of unified memory
  free and caps itself (L10: `WEIGHTEDIT_MAX_GB`, default 24; L11: `--mps-memory-gb`, default 16).
  A job states its footprint before it starts, and the next one waits for it to finish.

## 50. A task under discussion stays paused until the discussion concludes (Dec 6)
- **Decided by:** the user (Dec 6, 3:55 PM PT), correcting a first draft of this rule ("every
  step needs its own go"), which the user called wrong. Their rule: tasks the user is discussing
  or brainstorming stay paused until we come to a conclusion.
- **Rule:** while the user is discussing, brainstorming or asking about a task (its design, its
  stopping rule, its cost), that task does not start or resume, even if an earlier go covered it.
  It starts when the discussion reaches a conclusion. Approved steps the user is not discussing
  carry on as before.
- **First use:** the L10 agent loop (#64) was launched while the user was asking how it stops
  (WHAT_BROKE Process 9); it was killed with 0 variants scored and stays paused until that
  discussion concludes.

## 51. Continual learning has four levers; for the hackathon, improve the existing lookup tool (Dec 6)
- **Decided by:** user (Dec 6, 4:10–4:11 PM PT), after discussing why recall and update stayed flat
  (WHAT_BROKE Evaluation 13). Row design and cost notes: AI, agreed by the user
  ("yes").
- **Framing (the writeup's lesson):** a deployed agent that meets limits needs continual learning,
  through four levers: the prompt, the tools, the harness (new tools), and the weights (new data
  from what was observed in testing). Which to pull depends on the use case and the budget.
- **Choice for the hackathon:** improve the existing lookup tool inside the same tool interface
  (stemming, and the list of keys on a miss; fuzzy or embedding matching is the same idea). No new
  tools and no retraining: the evals don't change, so there is little reason to add a tool and
  relearn its use.
- **Reporting:** the main table stays on the original tools. A clearly labelled "improved lookup"
  row is added for our models (base, SFT v2, RL 300, plus at most one cheap baseline), since a
  better lookup helps every model. The dev gain of 51.8 → 57.9 (WHAT_BROKE Environment 2) came
  from a bundle that included `memory_list`, a new tool, so it is not quoted for the tool-only fix.
- **Rejected for now:** a "less abstain" weight edit (risk of invented memories and side effects,
  and no clean direction yet); the new `memory_list` tool; an SFT top-up; reward-rework RL (next
  round).
- **Steering:** not servable on stock vLLM, which has no activation hook; that is a limit of our
  eval stack, not of steering. HF transformers hooks or MLX (the on-device demo path) could serve
  it. The best steering result fires only on decision tokens, so it can't be folded into weights.
- **Outcome:** a plan only; the improved-lookup row is not run. The L10 agent loop stays paused
  (DECISIONS 50).

## 52. Lookup v2 plan; over-abstaining on found updates is a P0 model/system bug (Dec 6)
- **Decided by:** the user. Over-abstaining on found updates marked P0 with its candidate fixes
  kept (Dec 6, 5:40 PM PT); the prompt change and weight edit moved out of the lookup plan into a
  model/system-bugs issue (#75) and a new lane L12 (5:42 PM PT); the lookup plan, the docs commit
  and the L12 lane signed off ("Yes to all", 5:43 PM PT). The lookup plan itself is AI-written.
- **Constraints:** same tool names and signatures, no retraining (DECISIONS 51); the main table
  stays on the original tools; Mac runs one model job at a time; train and test share probe
  templates (WHAT_BROKE Evaluation 15).
- **Lookup plan:** inside `memory_search` only, behind a store setting whose default stays the
  original search: (A) stemming; (B) a general embedding model (model2vec) mixed with BM25; (C)
  fill to 8 results with the newest notes when few match; (D) the key list on a miss; (E) a clearer
  history per key ("now: X since date; before: Y until date"), with keys that share a word shown
  together (the tool-side part of the P0); (F) score-first ranking. No hand-written synonym lists.
  Offline benchmark: replay the models' real queries against saved stores; tune on train/dev runs,
  report held-out on test runs; metrics found, hit@k, MRR, tokens, stale-first, false-hit, plus the
  probe question as a second query view. Keep a change only for >= 1 pt found without > 0.5 pt
  worse stale-first or false-hit or > 15% more tokens; stop after two changes in a row under 1 pt
  (cap 7). Branch `lookup-v2` off `work`; no merge until the user reviews results.
- **P0 (#75, lane L12), over-abstaining on found updates (WHAT_BROKE 38):** with the new value in the
  results, update is right ~55% and abstains ~40%. Order: fix E first (lookup plan), then a one-line
  system prompt change ("If a memory result answers the question, use it; prefer the newest
  version"), then only if needed a targeted gated weight edit from answered vs abstained
  found-update contrast pairs, guarding correct abstentions (LoCoMo adversarial). Metric:
  found-update abstain rate, beside found-update right rate and the correct-abstain rate.
- **Outcome:** the lookup work starts; #75 waits on fix E's result.

## 53. Lookup v2 result: stemming + static embeddings + history + keys on a miss (Dec 6)
- **Decided by:** AI, by the stopping rule in DECISIONS 52; adoption beyond the
  branch waits on the user's review. Branch `lookup-v2` (d55b30aa), not merged.
- **Constraints:** as in DECISIONS 52; the default everywhere stays the original search.
- **Benchmark:** replay of the models' real `memory_search` calls against saved stores (WHAT_BROKE
  Environment 16). Tune: train/dev runs (teacher v1, v1.1, Ministral dev; 7.9k cases). Held-out: test
  runs of base, SFT v2, RL 300 (3 seeds each) and 7 baselines (14k cases). Found = the gold value
  appears in the tool output, over recall + update probes whose answer was saved.
- **Ladder (tune found, model queries):** original 75.0 → (A) stemming 82.8 → (B) + model2vec
  `potion-base-8M` cosine above 0.2 mixed with BM25 94.9; then fill-on-miss +0.3, key boost 0, fuzzy
  0: two rungs under 1 pt, so the scan stopped. Rejected: score-first order (F) raised wrong-value-first
  3 → 17%, since old versions match as well as new ones; recency order stays. Always-fill to 8 reached
  89.0 but at ~5x tokens (353 per search). Coverage filter: found fell (WHAT_BROKE Evaluation 17).
  The embedding floor sets a found-vs-tokens trade (0.1: 97.7 at 218 tokens; 0.2: 94.9 at 106);
  potion-retrieval-32M and potion-base-32M sit on the same frontier, so the 8M model (lighter for
  the demo) was kept.
- **Output pieces:** (E) history adds ~1 pt found (older versions come along) and is the tool-side
  part of the P0 (#75); (D) keys on a miss adds ~0.1–1.9 pt. "v2" = A + B + D + E.
- **Held-out (model queries), original → v2:** all 74.3 → 95.5 found, update 64.2 → 93.7; SFT v2
  71.1 → 97.0; RL 300 70.7 → 96.2; base 59.7 → 95.2; baselines 79.9 → 94.2. Question-as-query view:
  71.5 → 91.2. Costs: tokens per search 74 → 143; distractor exposure on abstain probes 36.8 → 61.4%
  (to watch in the live eval's abstain score); wrong-value-first 3.9 → 3.3%.
- **Not done:** the live "improved lookup" eval row (needs its own go); a browser embedder for the
  demo (the TS port matches Python on a parity fixture, but the demo still runs the original search).

## 54. Results are reported by phase; SFT v1 is dropped from every eval (Dec 6)
- **Decided by:** the user (Dec 6, 8:21 PM PT: phases; 8:44 PM PT: "we can safely ignore SFT v1 from
  any evals").
- **Choice:** the results table runs base → SFT v2 → RL 150 → RL 300 → Tool improvement (RL 300 with
  lookup v2, DECISIONS 53). SFT v1 gets no judging, IFEval or external benchmark. Comparison models
  keep their original-tool scores, and the table says so; their offline lookup v2 numbers may be
  quoted as retrieval, not MemScore.
- **Remaining final-eval work (#22):** contamination report and the frozen phase table ($0);
  optional IFEval and external benchmarks for RL 150 and the Tool improvement row (~$1–4 each on
  Modal, each with its own go). The lookup v2 live eval was declined for now (8:21 PM PT).- **Update (user, 8:45 PM PT):** RL 150 is optional too: its existing 3-seed MemScore can stay in
  the table, but it gets no further eval spend unless asked. Core rows: base, SFT v2, RL 300, Tool
  improvement.

## 55. Hold the lookup v2 retraining and RL plans; next is the end-to-end demo (Dec 6)
- **Decided by:** the user (Dec 6, 9:08 PM PT: "let's hold all retuning and RL plan then").
- **Context:** redoing SFT v3, RL and the comparison rows on lookup v2 was costed at ~$100–170, and RL
  does not fit Modal's $39; the Baseten credit likely can't host our model (RESOURCE_ALLOCATION 21),
  so demo hosting needs HF or Modal credit.
- **Choice:** no SFT v3, no RL on v2, no comparison reruns for now; lookup v2 stays on its branch
  with offline results (DECISIONS 53). Next: an end-to-end demo with RL 300 served from an HF
  Inference Endpoint and the agent and UI hosted on Lovable.


## 58. Free HF private storage by deleting rebuildable merged copies (Dec 7)
- **Decided by:** user (Dec 6, 9:39 PM PT, "ok with all the goes. go ahead and clean"), on the
  stays/goes inventory.
- **Constraint:** the RL-300 upload hit "Private storage limit reached" (WHAT_BROKE On-device and
  serving 4). Private storage held ~98.3 GB: the `halo-runs` bucket (90.2 GB) plus the private SFT v1
  repo (8.06 GB) and the dataset (0.06 GB).
- **Options:** upgrade the HF plan; publish a model early (its card isn't reviewed); delete copies.
- **Choice:** delete only full merged copies that a small adapter can rebuild (base + SFT adapter, and
  for RL also the sft-v2 adapter; L11's analyses already work this way, `interp/models.py`):
  - **Gone (64.5 GB):** `halo-runs/grpo-main-v2/merged`, `merged-25`, `-50`, `-75`, `-100`, `-125`
    (6 × 8.06 GB); `halo-runs/sft-smoke/merged` (8.06 GB); the model repo
    `Sajjadur/memory-agent-qwen3-4b-sft-v1` (8.06 GB, a second copy made for Baseten, which never
    served it).
  - **Kept:** every `checkpoint-*` folder (adapters and optimizer state, so any step can resume or be
    re-merged), `sft-v2` (merged included), `sft-v1` in the bucket (merged and checkpoints),
    `grpo-ab-a`, `grpo-ab-b` (with its step-200 `merged`), evals, data, the `halo-memory-rl` dataset.
  - **Copied to the Mac first:** the `sft-smoke/checkpoint-10` adapter (the one adapter not yet
    there), into a local adapters folder on the Mac, which now holds all 17 adapters.
- **Implication:** using one of the deleted steps as a full model (serving, an eval) needs a re-merge
  first, minutes on CPU, equal to the old copy up to bf16 rounding. No analysis or result reads them.
- **Outcome:** 70 bucket files + 1 repo deleted, checked against a dry run (nothing outside the list).
  Bucket 90.2 → 33.75 GB. RL-300 then uploaded to the private repo
  `Sajjadur/memory-agent-qwen3-4b-rl300` (8.06 GB, config, tokenizer and draft card present). Private
  total ~41.9 GB. Modal ~$0.01.


## 59. One submitted model: drop Ministral-8B training (lane L8) (Dec 6)
- **Decided by:** the user (Dec 6, 9:45 PM PT: "no point training ministral since only one model is
  allowed").
- **Context:** the competition judges one submission per track, with one checkpoint. Lane L8
  (Ministral-8B, #60, issues #49–53) would only have added a second model that can't be submitted.
- **Choice:** drop L8. The entry is Qwen3-4B-Instruct-2507 (RL-300) alone. Lane L9 (gpt-oss-20b) falls
  under the same logic and is treated as dropped unless the user says otherwise (AI reading, not
  reviewed by the user).
- **Outcome:** no L8 spend. Effort moves to the submission basics.

## 61. L14's suite and its 2-point gate (Dec 6)
- **Decided by:** the user approved lane L14 and its paid run (Dec 6, ~9:58 PM PT: "let's execute
  L14"). The parameters below are an AI decision, not reviewed by the user.
- **Constraints:** the judges run a short, unknown, fixed set of general checks on base and ours, in
  four areas (instruction following, knowledge, math, tool use); a clear drop costs points. Budget
  ~$2–4 on Modal; one H100; results by Dec 8.
- **Options:** (a) lm-eval's standard tasks with log-likelihood scoring; (b) small public sets scored
  through the chat API, as the model is served; (c) larger sets (MMLU-Pro, full BFCL) at several
  times the cost.
- **Choice:** (b). IFEval full 541 (prompt-level strict, through `guardrails.ifeval`); GSM8K test 500
  drawn with seed 0; MMLU 20 per subject × 57 = 1,140, seed 0; BFCL v3 simple 400 + multiple 200
  scored by AST. Temperature 0, seed 0, max_tokens 1,024, one run. Gate: a candidate fails a skill
  more than 2.0 points (absolute) below base on the point estimate, with the paired bootstrap 95% CI
  and McNemar's exact p beside it. Why: sizes that keep the CI near ±2–3 points for ~$1 a model;
  absolute points because the judges compare scores, not ratios.
- **Outcome:** run Dec 6 for $1.40. IFEval fails for SFT v2 (−3.3) and RL-300 (−3.7); GSM8K, MMLU and
  BFCL pass (WHAT_BROKE Evaluation 20). Run-to-run drift is ~±1 point (Evaluation 19), so a result
  within a point of the gate needs a second run.

## 63. Own scorers for GSM8K, MMLU and BFCL instead of lm-eval (Dec 6)
- **Decided by:** AI decision, not reviewed by the user.
- **Constraints:** the models are served by vLLM's OpenAI-compatible chat API, which has no
  log-likelihood endpoint for lm-eval's multiple-choice scoring; BFCL's own harness needs its package
  and model handlers; no judge should be needed.
- **Options:** lm-eval generation tasks (their prompts and answer regexes target base-model few-shot
  formats); BFCL's official harness; a small scorer of our own for each set.
- **Choice:** own scorers in `guardrails/regress.py`: GSM8K last number vs gold; MMLU first standalone
  A–D (parse failures counted wrong and reported); BFCL functions sent as OpenAI `tools` and the
  returned `tool_calls` matched by AST against BFCL's possible answers (BFCL's string normalisation,
  int accepted for float, optional arguments). IFEval stays on lm-eval. Why: one code path that works
  on any OpenAI-compatible server, testable on CPU, no extra dependency in the image.
- **Outcome:** 45 CPU tests; the BFCL scorer gives 600/600 on BFCL's own answers after one fix
  (WHAT_BROKE Evaluation 18). Scores are not directly comparable to published leaderboard numbers,
  only between our models.

## 64. Ignore the Vellum personas: not published, not reported (Dec 6)
- **Decided by:** the user (Dec 6, 10:38 PM PT: "ignore vellum personas and do not report").
- **Context:** the Vellum-RSI persona splits (from another of the user's projects) were a
  side eval (46.6 RL-300 / 44.0 SFT v2 / 34.9 base, judged) and pinned dev/test anchors. Publishing
  them would need a license check.
- **Choice:** don't publish them, and leave them out of the submission, the writeup, the cards and the
  plan. MemScore stays on our own convomem-memops test split.
- **Follow-up:** the code still uses them. `memory_agent/data/frozen.py` imports `convomem_arena`,
  which isn't public, and rebuilds the anchors; `splits/*.json` and `data/manifests.py` copy the
  vellum splits; `guardrails/contamination.py` and `data/build.py` reference them. This is tracked as
  proposed issue L13.9: remove or gate that path on the submission branch, and confirm the main build
  and eval run without `convomem_arena`.

## 65. Lane L15 (SFT v3 + RL on lookup v2): budget and order of paid steps (Dec 6)
- **Decided by:** AI decision, not reviewed by user (proposal; the user asked "do we have the budget?" on Dec 6, 10:39 PM PT and the lane is approved in principle; each paid step still needs a go).
- **Constraints:** HF ~$138 left of $150, guard blocks at 80% ($120 spent), so ~$108 usable; demo hosting is paused but needs HF ($3 test cap now, more later). Modal ~$42 left (98% guard). Nebius ~$38 left (90% guard, ~$28 usable). OpenRouter ~$13. Cutoff Dec 13, 11:59 PM PT. HF has never finished a long RL run (WHAT_BROKE training 4, 7, 19).
- **Options:** (a) all on Modal: GRPO alone (~$54 for 150 steps) does not fit $42. (b) GRPO on HF 2× RTX PRO 6000 ($5.50/h, $0.37–0.55/step, OOM at batch 2 in the past). (c) GRPO on HF 2× H200 ($10/h, same hardware as the Modal runs that worked, ~$0.36/step at 8 generations).
- **Choice (proposed):** SFT v3 data on Nebius (cap $20), SFT v3 on HF 1× H200 (cap $10), SFT v3 eval + L14 gate on Modal (~$5) and STOP: RL only if SFT v3 fixes IFEval. Then HF 2× H200 GRPO smoke (cap $5), GRPO 150 steps (est. $54, cap $70), final evals on Modal (~$5). General data = base-model self-distillation (Qwen3-4B-Instruct answers its own prompts), so no Claude or third-party model outputs and the base's instruction-following style is replayed.
- **Outcome:** awaiting the user's go. **Cost:** $0.

## 66. L15 teacher data on Baseten, at v2's full size (Dec 6)
- **Decided by:** user (Dec 6, ~10:48–10:49 PM PT; the option "Baseten, full size",
  and the user's own message "why baseten cap is $35? it's not used for anything else").
- **Context:** the v2 teacher data cost ~$31 on Nebius (WHAT_BROKE training 41); Nebius has ~$28 usable
  under its guard, Baseten ~$87 and no other use.
- **Choice:** gpt-oss-120b on Baseten (`eval.py --provider baseten`, $0.10 / $0.50 per 1M in/out),
  with `--lookup v2` on every stage. A 20-episode pilot first; each later stage is projected from the
  pilot's $/episode and refused, not shrunk, if it would cross the cap.
- **Outcome:** pending (pilot next). **Cost:** $0 so far.

## 67. Use Baseten's whole usable balance for L15 data (Dec 6)
- **Decided by:** user (Dec 6, 10:49 PM PT: "it's not used for anything else. so it should be fully
  utilized").
- **Choice:** cap = Baseten's usable balance under its 90% guard (~$87 on Dec 6: $90 − $2.98 spent),
  spent in stages: A pilot (20 episodes); B v2-size re-roll (unhinted 1,000 + hinted 1,004, ~$20–31);
  C a second sample of all 2,004 at temperature 0.7 for best-of-2 (v2 kept only 338 of 2,004
  episodes whole at objective 1.0); D targeted episodes (update chains, missed searches) with what
  is left minus $5. The demo-serving earmark (`budget.py` serving cap $40.5) stays in the code but is
  not drawn on: Baseten does not host our model.
- **Outcome:** pending. **Cost:** $0 so far.

## 68. RL paused until SFT v3 is reviewed (Dec 6)
- **Decided by:** user (Dec 6, 10:50–10:51 PM PT: "also why stop before RL?", then "let's pause RL
  then.").
- **Choice:** the teacher data, SFT v3 and its eval (MemScore on lookup v2 + the L14 gate) go ahead;
  no GRPO smoke or run until the user has seen SFT v3's results. RL v3 prep (grpo-v3.yaml with
  `lookup: v2`, the RL dataset build, the env's `lookup` option) is code only.
- **Outcome:** in force.

## 69. SFT v3 data recipe on lookup v2 (Dec 6)
- **Decided by:** AI decision, not reviewed by user. Code: branch `l15-sft-v3`, `memory-agent/sft/v3/`.
- **Constraints:** the student must learn lookup v2's tool outputs, so every teacher stage and the
  eval select `--lookup v2` (the original search stays the default everywhere); the build refuses a
  stage whose `run.json` doesn't say v2. No other model's outputs in the general data (DECISIONS 65).
- **Choices:**
  - Same 1,000 + 1,004 split as v2 (seed 2 / seed 4; checked: `random.Random(2).sample` gives v2's
    exact 1,000). The hinted half uses a new teacher-only hint "proactive+lookup": search again with
    other words (the keys v2 lists on a miss) before abstaining, and answer with the newest value.
    It targets WHAT_BROKE training 38 (lookups miss; update over-abstains).
  - Best of n per episode (highest objective), then v2's keep rules; from below-bar episodes, passing
    probe conversations of proactive, update and recall (v2: proactive only).
  - Targeted: "update chain" = ConvoMem changing_facts item with 3+ evidence turns (267 train
    episodes; a single N5 correction doesn't count, since most episodes have one); "missed search" =
    a failed probe after a `No matching notes.` result (455 of v2's 2,004 runs). Their passing rows
    (update answers from chains; probes that searched again after a miss) count twice.
  - General rows: Qwen3-4B-Instruct-2507's own greedy answers (mlx_lm on the Mac, free) to
    allenai/RLVR-IFeval prompts (ODC-BY 1.0; IFEval-style constraints, checked by our own checkers,
    unknown constraint types dropped) and GSM8K **train** (MIT; last number = gold), ~2:1, ~15% of the
    final rows, with no tool specs (IFEval and GSM8K run without tools). A 13-gram + exact index over
    IFEval, all GSM8K test, the L14 MMLU/BFCL items and MemScore test/dev drops any overlapping prompt.
  - SFT v3 config = v2's hyperparameters (sft-memory-v3.yaml).
- **Outcome:** CPU dry runs pass (tests/test_sft_v3.py); a dry build on v2's own runs reproduces v2's
  clean counts (1,428 sessions; 158/41/13/2 dropped, 237 repeats). **Cost:** $0.

## 70. Lane L12, model and system bugs (Dec 6)
- **Constraints:** the update over-abstain bug (#75: right ~55%, abstains ~40% even when the search
  shows the new value) is a model/prompt problem, not a lookup problem. The user asked to keep the prompt
  change and the weight edit out of the lookup-tool plan (DECISIONS 52). LANES.md changes need sign-off.
- **Options:** keep #75 as a standalone P0 issue; or open a lane for model and system bugs.
- **Choice and why:** a new lane, L12 "Model and system bugs" (P0), approved by the user Dec 6 5:43 PM PT
  ("Yes to all"). It gives later model/harness bugs one home. Fixes run in order: L12.1 (#75) tracks the
  found-update abstain rate and reads lookup v2 fix E's effect; L12.2 is the one-line prompt change;
  L12.3 is a gated weight edit only if both leave the gap, guarding correct abstentions.
- **Outcome:** LANES.md section L12 added; lane issue #76, with #75 as its sub-issue. Nothing runs yet.
  **Cost:** $0.

## 71. System prompt v2: how to use what a search finds, with examples (Dec 6)
- **Decided by:** user (Dec 6, 11:03 PM PT: adopt the L12.2 "use the found note" rule now, for SFT v3's
  teacher data, SFT, eval and later RL; the user asked for better wording and examples). Exact text and
  example values: AI decision, not reviewed by user.
- **Context:** issue #75 / WHAT_BROKE training 38: when the note is found, update still abstains ~40%.
- **Choice:** `episode.SYSTEM_PROMPTS["v2"]` = v1 plus a "Using what you find" block (answer from a found
  note; a changed fact's "now" value is the answer; say you don't know only when nothing answers, after
  searching again) and three examples. v1 stays the default everywhere, so base, SFT v2 and RL-300
  numbers reproduce; L15 passes `--prompt v2` (eval.py, teacher stages, halo_env `prompt`, grpo-v3.yaml),
  and the SFT v3 build refuses a stage whose run.json isn't lookup v2 + prompt v2. The demo carries the
  same text behind `PROMPT_VERSION` (still v1 until it serves SFT v3). +202 Qwen tokens per system turn.
- **Example values:** the first draft's "El Paso" is in 21 test probes and "sister"/"coffee" in many eval
  items, so they were replaced by values found nowhere in train, test, dev or the external sets
  (Valletta → Asuncion, a sailing club moved from Mondays to Thursdays, a neighbor's cat).
- **Outcome:** code on `l15-sft-v3` (9eb37cad). **Cost:** $0.

## 72. Issue #75 in SFT v3 data, SFT and RL (Dec 6)
- **Decided by:** user (Dec 6, 11:00 PM PT: cover #75 in data gen, SFT and RL). Exact design: AI decision.
- **Choice:** `memory_agent.overabstain` defines a probe as *found* when every `must_include` group is in
  a `memory_search` result of its conversation, and *over-abstained* when its FINAL abstains anyway.
  (1) The SFT v3 build drops teacher probe rows that over-abstain; correct abstains stay. (2) eval.py
  reports `found_abstain` (found_update_abstain_rate first) in every summary: a ship gate for SFT v3 and
  the next RL, beside the abstain score. (3) GRPO reward term `found_abstain_penalty`, off (0.0) until RL
  resumes (DECISIONS 68). (4) Update-chain answers and search-again-after-a-miss rows count twice.
- **Baseline from saved replies ($0):** SFT v2 0.178 (98/551 found update probes abstained), RL-300 0.176
  (95/539), base 0/6.
- **Outcome:** code on `l15-sft-v3` (e125a572). The filter drops 0 of v2's rows: code-scored passing rows
  never abstain on an answerable probe, so the filter is a safety net; the training signal comes from
  (3), (4) and prompt v2 (71).

## 73. L15 teacher data: Mistral Large 3 takes the 665 hard episodes, Nebius the rest (Dec 6)
- **Decided by:** user (Dec 6, 11:12–11:21 PM PT: "pick the 665 hard cases for mistral. the rest for
  nebius", "do Mistral first", "I don't want any nebius margin to be left"). Baseten gets none (its
  account limit of 15 requests/min would take ~23 h for 500 episodes). Stage definitions: AI decision.
- **Constraints:** balances from the user's consoles, not the ledger (WHAT_BROKE infra 8): Mistral $84
  left, Nebius $48 left. Mistral Large 3 = `mistral-large-2512` (`mistral-large-latest` is Large 4),
  $0.50/$1.50 per 1M tokens (Mistral pricing page), 30 requests/min and 800k tokens/min (response
  headers, one call). Nebius gpt-oss-120b: the v2 teacher re-roll cost $49.24 on the console for ~2,000
  episodes, ~$0.024/episode, matching the ledger's teacher rows.
- **Hard episodes (665 of 2,004 train, existing episodes, nothing new):** 267 update chains
  (changing_facts, one fact changed 3+ times) plus 455 where v2's gpt-oss runs failed or abstained after
  a `memory_search` returned "No matching notes."; 57 are both.
- **Choice:** stage `hard` on Mistral (hint proactive+lookup, temperature 0, ≤28 requests/min, guard 90%
  of the credit = $74 room) launched first; then on Nebius the 1,339 other episodes with v2's seeds and
  hint split (`base-unhinted`, `base-hinted`), cap $47.30 of ledger teacher spend (guard raised to 100%
  of the credit at the user's request; the console's hard limit stops calls past it). All lookup v2 +
  prompt v2. What the Nebius remainder (~$14) buys is held for the user: second samples of the hard
  episodes (best-of-2 with Mistral, failing Mistral traces first) were proposed instead of easy ones.
- **Outcome:** pending.


## 74. Nebius leftover goes to second tries on the hard episodes; SFT v3 takes every passing row (Dec 6)
- **Decided by:** user (Dec 6, 11:25 PM PT: "hard 665 mistral; 1339 rest to nebius; if nebius has money
  left, run as much of 665 hard cases you can run; then pick the entire data for SFT v3"). Order within
  the hard set: AI decision.
- **Choice:** stage `second-hard` on Nebius gpt-oss-120b (temperature 0.7, hinted, seed 5) after the
  1,339 base episodes, over the 665 hard episodes: those whose Mistral `hard` run scored below objective
  1.0 first, then the rest, until the $47.30 cap stops it. The SFT v3 build keeps every row that passes
  its filters (best of n per episode across both teachers, objective/leak bar, #75 found-abstain filter,
  `sft_clean`, contamination check on general rows) plus self-distilled general rows at 15%; no subset.
  `generated_with` names the teacher of each row.
- **Outcome:** Mistral `hard` launched 11:26 PM PT (l15-sft-v3 2fb13b6b). Pending.

## 75. SFT v3 is compared on lookup v2 + prompt v2, against SFT v2 re-scored the same way (Dec 7)
- **Decided by:** user (Dec 6, 11:29 PM PT: "report evals. compare with v2"); the setting: AI decision.
- **Constraints:** SFT v3 is trained on lookup v2's tool outputs under prompt v2, so it is evaluated that
  way; SFT v2's saved numbers used the original search and prompt v1. Comparing across settings would
  credit the training for what the search and prompt do (worth +7.1 judged points to SFT v2 alone,
  WHAT_BROKE evaluation 23).
- **Choice:** every model in the L15 table is scored on test, 3 seeds, code + judged (`rejudge.py`,
  OpenRouter judge), lookup v2 + prompt v2, and each number names its setting. SFT v2 re-scored
  (eval-sft-v2-lv2-test, 60.1 judged). RL-300 on the same setting (~$1 Modal) waits for the user's go,
  since new paid baselines need one.
- **Outcome:** SFT v3 71.4 judged vs SFT v2 60.1, same setting (WHAT_BROKE evaluation 24). RL-300 has only the
  original-setting number (57.7); it was not re-scored.

## 76. Leftover Nebius: hard rounds, then base retries (Dec 7) — no leftover existed
- **Decided by:** user (Dec 7, 6:21 AM PT, picked option: "Hard rounds, then base retries"; 3–4 hard rounds,
  stop early if a round adds few passing episodes, then second tries on base episodes below 1.0).
- **What happened:** the choice rested on my wrong $0.0035/episode figure (WHAT_BROKE evaluation 22).
  Nebius had already reached its $47.30 cap at 3:59 AM PT: second-hard (665 episodes, 226 at objective
  1.0), hard-r3 (391, 61 new at 1.0), hard-r4 (322, 28), hard-r5 stopped by the cap (86 of 289, 5).
  That is 4 rounds on the hard set, within the user's 3–4, and the yield was falling as the user's rule
  anticipated. No base retries ran: no Nebius credit is left. Mistral has ~$57 of room after its 665
  hard episodes; base retries on Mistral would need the user's go.

## 77. RL after SFT v3: proposed strategy, not started (Dec 7)
- **Decided by:** proposal by me (AI); RL stays paused until the user's go.
- **Constraints:** SFT v3 is 71.4 judged and passes L14; RL-300 from SFT v2 gained +4.8 judged on the original
  setting, mostly forget, and failed IFEval. GRPO needs groups whose rewards differ: 55/300 test episodes are
  perfect on all 3 seeds, 89/300 differ across seeds. Remaining errors: P1-hard-constraint, N10-relative-date,
  N2-forget-delete, CM recall/preferences (WHAT_BROKE evaluation 25).
- **Options:** (a) stop at SFT v3; (b) GRPO from SFT v3 on all train episodes; (c) GRPO from SFT v3 on a
  curriculum of train episodes where SFT v3 is below 1.0, weighted to the four weak nuances, with the L14 check
  at each saved step.
- **Recommendation:** (c), short (100-150 steps), from SFT v3, start from the checkpoint that passes L14 and keep
  the best step on validation + L14. Filtering out perfect episodes saves ~20% of rollouts that give no gradient.
  Expected gain is a few points on forget/proactive (what RL-300 moved), not on recall that needs saving earlier.
- **Outcome:** pending the user's go.

## 78. RL v2: GRPO from SFT v3 on HF, RL-300 re-scored, a go/no-go gate every 25 steps (Dec 7)
- **Decided by:** user (Dec 7, 11:47 AM PT: "Let's run new RL (v2) on HF on top of SFT v3 ... log every 25
  step and report progress in terms of score. in parallel rescore RL-300 (the v1) in modal. then score RL v2
  on modal. then give me the leaderboard"; picked option "Go as costed", ~$70 expected, ~$95 worst case). Intent of the
  stop rule: user (Dec 7, 11:51 AM PT: "the 25 steps scoring are for use to judge whether we should continue
  RL. for marginal gains, we should stop"). The thresholds, the pool and the smoke-resume layout: AI decisions.
- **Constraints:** caps HF smoke + 150 steps $75 together, Modal checkpoint scores $10 + RL-300 re-score $2 +
  final $6, OpenRouter $0.50. SFT v3 is 71.4 judged (lookup v2 + prompt v2). HF has not finished a long RL run
  before (training 4, 7, 19); RL v1 ran on Modal 2x H200.
- **Choice:**
  - Reward unchanged from branch B: code checks + OpenRouter judge, per-category objective, KL beta 0.01 to
    SFT v3, #75 penalty off (found-then-abstain is already 0.5%), White Circle eval-only. Env lookup v2 + prompt
    v2 (`grpo/grpo-rl-v2.yaml`, judge `max_spend: 0.5`; v1 used $0.09 per 150 steps).
  - Pool: 400 train episodes (a private RL pool dataset), 100 per weak area: proactive constraint
    (P1), relative date (N10), delete on request (N2), conversational recall/preferences (CM). Ranked from the 8
    judged teacher-v3 runs on train: probes passed in some runs and failed in others first (learnable, so
    groups vary), most-failed first, then never-passed (only N10 needed those: 68 learnable). No test data.
    150 steps use 150 episodes (1 prompt x 8 generations per step).
  - HF 2x H200: a 5-step smoke saving checkpoint-5 (verifies vLLM loads SFT v3, rewards vary in groups, the
    bucket save); the main run resumes from that checkpoint-5, which is the resume test and keeps those 5 steps.
  - Each 25-step checkpoint: adapter from the bucket to the Modal volume, merged onto SFT v3, 1 seed test
    judged + code. Stop rule: (a) at step 50, stop if below 72.9 (71.4 + 1.5 seed noise); (b) after that,
    continue only while a checkpoint beats the best so far by >= 1.0; two in a row without that, stop; (c) any
    time, stop below 68.4 or on a reward collapse. On stop: cancel the HF jobs, keep checkpoints, score the best
    checkpoint 3 seeds + L14.
  - RL-300 re-scored on Modal on the new setting (3 seeds) for the leaderboard.
- **Change (Decided by: user, Dec 7, 12:02 PM PT: "you should as me after step 50"):** no automatic step-50
  threshold. The main run is launched with `--max-steps 50`, so it saves checkpoint-50 (with optimizer state) and
  stops by itself: no GPU burns while waiting. Checkpoints 25 and 50 are scored (1 seed, judged) and sent to the
  user; it resumes only on the user's go (restart ~10-15 min of 2x H200, ~$2-3). The safety stop before step 50
  stays (score > 3 below 71.4, or reward collapse). The >= 1-point rule applies after 50 only if the user resumes
  and does not say otherwise.
- **Outcome (Dec 7, 2:05 PM PT):** RL-300 on the new setting 63.7 judged / 70.3 code (3 seeds). RL v2 1-seed
  judged / code: step 5 71.7 / 77.3, step 25 72.3 / 78.3, step 50 72.3 / 78.2, vs SFT v3 71.6 / 77.8 on the same
  seed: +0.7, inside seed noise, flat from 25 to 50. Only delete-on-request moved (77 -> 83 of 119); constraint,
  relative date and conversational recall did not. Spend: HF $21.1 (smoke $2.8 + steps 6-50 $18.3), Modal $3.6,
  judge ~$0.05. Stopped at step 50 as the user asked; my recommendation is to stop RL and finalize (step 50,
  3 seeds + L14). Waiting for the user's call.
- **Resume to 75 (Decided by: user, Dec 7, 3:23 PM PT: "resume RL to 75"):** resumed from `memgrpo-93f5b2/checkpoint-50` with
  `--max-steps 75` (constant LR), run `memgrpo-63fb81`, 1.6 h timeout ($16 guard estimate, ~$9-12 expected).
  Checkpoint-75 is scored on seed 0 like 25 and 50; then the user decides again. Baselines not approved.
- **Step 75 (Dec 7, 4:35 PM PT):** 72.6 judged / 78.7 code on seed 0 (SFT v3 71.6, step 50 72.3): +0.3 over the
  best so far, a miss under the >= 1-point rule. Proactive +5.4 (constraint probes 57 -> 61 of 119), recall +1.6.
  HF steps 51-75 $10.3 (RL v2 total $31.4); Modal $4.2 for all scoring. Recommendation: stop, finalize with
  step 75 (3 seeds + L14). Waiting for the user.

## 79. Outside baselines re-scored on lookup v2 + prompt v2 (Dec 7)
- **Decided by:** user (Dec 7, 4:18 PM PT: "sounds good. let's run Luna GPT-5-mini Muse Spark 1.3 evals. also
  run GPT-oss-120b and gpt-oss-20b eval in baseten. also run ministral 8B eval in mistral"). Seeds, caps and the
  Baseten pacing: AI decisions on the plan the user said "sounds good" to.
- **Constraints:** OpenAI $79 left (console), Meta $77, Baseten ~$97 ($40.5 earmarked for serving), Mistral
  included-usage allowance ~$0.35 under its 95% guard, Nebius ~$0.50. Baseten Model APIs allow ~15 requests/min.
- **Choice (all test, lookup v2 + prompt v2, judged afterwards with `rejudge.py`; `results/baselines-lv2/run.sh`):**
  - GPT-6 Luna, 3 seeds, $1.80 cap each (~$1.3 a seed measured before).
  - gpt-5-mini, seed 0 first, $11 cap (~$9.5 a seed); seeds 1-2 only if 2x the measured seed fits the cap.
    OpenAI baseline earmark 25 -> 60, final-eval/judge reserve 50 -> 10 (the judge runs on OpenRouter).
  - Muse Spark 1.3 on Meta, seed 0, $15 cap (~$13 a seed); more seeds on the user's call.
  - gpt-oss-120b on Baseten, seed 0, $3 cap, 2 workers at 10 requests/min (8 workers at 14/min hit 429s and
    skipped an episode; restarted with `--resume`): ~22 h a seed.
  - Not run: gpt-oss-20b is not on Baseten's Model APIs (listed Dec 7); Ministral 8B (~$1.1 a seed) does not fit
    Mistral's included allowance (~$0.35 under the guard) and could pause the account; both reported to the user.
- **Outcome:** launched 4:22-4:27 PM PT. Pending.

- **Outcome (Dec 7, 9 PM PT):** gpt-5-mini 3 seeds: judged 66.1 (65.6 / 66.0 / 66.8), code 71.9. Muse Spark 1.3
  2 seeds: judged 36.2 (36.2 / 36.1), code 36.3; Meta ledger 82.39 of 100 used. Ministral 8B stopped at 76
  episodes and Mistral Large at 8 when Mistral's included usage ran out (81). gpt-oss-120b on Baseten: 81 of
  300 episodes of seed 0 at 2 workers / 10 RPM, still running. Stopped by the user (Dec 7, 10:42 PM PT: "stop gpt-oss-120b on Baseten") at 107 of 300 episodes; partial, not
  reported. Baseten ledger ~$3.63 used in all. Leaderboard with base (84): memento 72.4,
  SFT v3 71.4, gpt-5-mini 66.1, RL-300 63.7, Luna 61.3, SFT v2 60.1, base 39.6, Muse 36.2.

## 80. Muse Spark 1.3: finish seed 0 and run seed 1; seed 2 does not fit (Dec 7)
- **Decided by:** user (Dec 7, 5:12 PM PT: "finish muse with all seeds"); trimmed to 2 seeds for budget: AI
  decision. RL v2 step 75 on 3 seeds + L14: user (Dec 7, 5:07 PM PT: "let's do that"), launched 5:09 PM PT.
- **Constraints:** Muse costs ~$29 a seed on the new setting (WHAT_BROKE evaluation 27); Meta ledger $38.04 spent
  of $100 (console $77 left before tonight), guard at 90% -> ~$52 usable. Three seeds would need ~$73 more.
- **Choice:** resume seed 0 from its 149 episodes (cap $16 for the remainder), then seed 1 (cap $30): <= $46.
  Muse is labeled 2 seeds on the leaderboard.
- **Outcome:** launched 5:14 PM PT. Seed 1 held at 5:15 PM PT: the user's console line "Free credits in use
  $64.86" can read as used or left; if used, only ~$35 is left and seed 1 does not fit. Seed 0's remainder (cap
  $16) runs either way. Waiting for the user.
- **Seed 0 complete (6:30 PM PT):** 36.2 judged / 36.5 code on 300 episodes, ~$32 in all (capped in three parts:
  $15, $16, $1.1 for the last 11). **Seed 1 (7:59 PM PT):** the user's consoles show Meta $49 left, so the $64.86 was
  credit left; seed 1 launched, cap $32.
- **RL v2 step 75 final (5:45 PM PT):** 72.4 judged / 78.3 code (3 seeds: 72.6, 72.2, 72.4) vs SFT v3 71.4 / 77.6
  (71.6, 71.8, 71.0). Paired bootstrap over episodes: +0.95 [-0.29, +2.17], p ~ 0.06. Proactive +3.7, forget
  +2.1, update -0.7, abstain -0.7. L14 PASS (IFEval -1.1 [-3.3, +1.1], GSM8K +1.6, MMLU +0.2, BFCL +0.7).
  Proposed as the submission model.

## 81. Mistral back on: $100/month limit at 90%; Ministral 8B re-scored (Dec 7)
- **Decided by:** user (Dec 7, 8:14 PM PT console: "$100 a month ... $29.39 of $100"); Ministral 8B from the user's
  4:18 PM PT go ("also run ministral 8B eval in mistral"), held only by the misread allowance (WHAT_BROKE infra 10).
- **Choice:** guard Mistral on $100 at 90%. Ministral 8B (`ministral-8b-latest`, as on the old setting), 3 seeds,
  lookup v2 + prompt v2, `--no-api-seed` (Mistral rejects `seed`; the first try skipped episodes on 422 and was
  restarted clean), 28 requests/min, $2 cap a seed (~$1.5 expected at $0.15/$0.15 per 1M). Mistral Large 3, 3 seeds
  (~$8 a seed, cap $27): prepared, not run; waits for the user.
- **Outcome:** launched 8:22 PM PT at 28 requests/min (copied from the Mistral Large teacher runs): ~7 h a seed.
  Mistral's headers show 1,500 requests/min and 2M tokens/min, so it was restarted at 8:31 PM PT without the
  throttle (`--resume` kept the done episodes): ~20 min a seed. Pending.
- **Mistral Large 3 (Decided by: user, Dec 7, 8:18 PM PT: "let's goo", replying to the offer of Ministral 8B and
  Mistral Large 3):** `mistral-large-latest` (as on the old setting), 3 seeds, $0.50/$1.50 per 1M, $9 cap a seed
  (~$8 expected), launched 8:35 PM PT alongside Ministral (Mistral allows 1,500 requests/min).
- **Stopped (8:30 PM PT, Mistral paused until Jan 1):** the included usage ran out at ~$30.05 ledger; both runs
  killed, partial episodes kept: Ministral seed 0 76/300 (62.4 judged on those 76, not comparable), Large seed 0
  8/300. No Mistral row on the new setting; the old-setting rows stay, labeled. Guard set to refuse Mistral.


## 82. Organizers allow an OpenRouter judge in eval_command; evals get 2 h per seed (Dec 7)
- **Decided by:** the organizers (Discord; answers relayed by the user Dec 7, 11:44 AM PT). The headline-metric
  choice is still the user's (proposed L13.0).
- **Answers:** an OpenRouter judge in `eval_command` is fine. They run it with their own key read from the env;
  we commit no key and keep token use modest. Evals get 2 h per seed, separate from the 30-minute limit
  (`run.command` = the training run, `eval_command` = the eval). An evaluator folder on top of `base_commit` is
  fine.
- **Consequence:** a judged headline is viable. The wrapper's judged mode reads `OPENROUTER_API_KEY` from the env,
  fails clearly without it, and logs token use. The retrain recipe can keep the judge in the reward.

## 83. Submit RL v2 step 75 as "memento" (Dec 7)
- **Decided by:** the user (Dec 7, 8:31 PM PT: "RL v2 is what we should submit since it's the leader. let's call
  it "memento"").
- **Context:** RL v2 = GRPO from SFT v3, step 75 (78). Judged MemScore 72.4 over 3 seeds (code 78.3), above
  SFT v3's 71.4 (code 77.6), both on lookup v2 + prompt v2. Passes the L14 general-skills gate (61). This
  supersedes the earlier RL-300 plan.
- **Choice:** the submitted model is RL v2 step 75, named memento. SFT v3 is the fallback.
- **Consequences:** lookup v2 and prompt v2 go on the submission branch and into `eval_command`, which reverses
  the earlier "leave lookup v2 out" recommendation. The recipe covers SFT v3, then RL v2 to step 75. The results table states which tool each row used.

## 84. Score the base model on lookup v2 + prompt v2 (Dec 7)
- **Decided by:** the user (Dec 7, 8:39 PM PT: "score base").
- **Constraints:** the manifest's `result.baseline` is the base model under our eval_command, which now runs
  lookup v2 + prompt v2; the only base number we had (30.7 judged) is from the old setting. Cap $2.50.
- **Options:** reuse the old-setting 30.7 (wrong setting); score on Modal H100 (~$1.15 last time for 3 seeds);
  score on the Mac overnight (slow, competes with other model jobs).
- **Choice:** Modal, `evaluate --run eval-base-lv2-test3 --data episodes_test.jsonl --seeds 0,1,2 --lookup v2
  --prompt v2`, then `rejudge.py` per seed (OpenRouter judge). Guard OK (estimate $4.29 is the 1 h timeout
  ceiling; expected ~$1.2).
- **Outcome:** base on lookup v2 + prompt v2: judged MemScore 39.6 (seeds 39.3 / 39.5 / 40.1), code 42.6.
  Per category: recall 31.7, update 33.0, forget 34.3, proactive 3.7, abstain 95.5. memento (72.4) is +32.8
  judged over base in the same setting. Each seed ran ~4.5 min; app ~16 min, ~$1.15 Modal; judge ~$0.007.
  Results: results/evals/eval-base-lv2-test3.

## 90. Four more outside baselines: gpt-oss-20b, gpt-oss-120b, Ministral 3 8B on Modal; GLM 5.4 on Baseten (Dec 7)
- **Decided by:** the user (Dec 7, 10:56 PM PT: "let's do these", on the estimate table: gpt-oss-20b and
  Ministral 3 8B on 1×H100 ~$3–4 each, gpt-oss-120b on 1×H200 ~$7–9, GLM 5.4 on Baseten ~$40–90; 3 seeds each).
  (Numbers 85–89 are on branch `submission`; this one follows them.)
- **Constraints:** Modal ~$31.7 left (guard 98% of $230); Baseten ~$96 left (guard 90%); Mistral's API paused
  (81), so Ministral is self-hosted; gpt-oss-120b on Baseten ran ~22 h/seed at its rate limit (stopped, 79).
- **Choices:**
  - Modal `evaluate` on lookup v2 + prompt v2, test set, seeds 0,1,2. Each outside model gets its own vLLM
    tool parser (`SERVE_FLAGS`: `openai` for gpt-oss; `mistral` plus Mistral's tokenizer/config/load format for
    Ministral). New `--gpu H100|H200` (H200 $4.99/h) so gpt-oss-120b's ~65 GB weights leave KV-cache room.
    Timeouts: 1.3 h for the two small models ($5.58 cap each), 2 h for 120b on H200 ($9.98).
  - Ministral **3** 8B (2512), not 2410: Mistral's `ministral-8b-latest`, which we scored before, should
    point to the newer model (not confirmed).
  - GLM 5.4 (`zai-org/GLM-5.4`) via `run.sh glm`: a 5-episode probe first ($0.36 at list price, 43 s, 124 calls,
    no 429s, so ~185 RPM works, unlike gpt-oss-120b). That projects ~$21.6/seed at list price without cache
    credit, so 3 seeds fit; cap $25/seed, 6 workers.
- **Outcome (collected Dec 8 evening):**
  - GLM 5.4 on Baseten, 3 seeds: judged **76.6** (76.1 / 76.1 / 77.6), code 79.9. Per category: recall 62.9,
    update 88.2, forget 84.9, proactive 54.2, abstain 92.9. It is above memento (72.4 / 78.3), mostly on
    recall (+9.1) and proactive (+12.0); memento is ahead on abstain (95.7). Ledger $65.12 at list price
    (no cache credit counted), under the $75 of caps.
  - gpt-oss-20b, gpt-oss-120b, Ministral 3 8B on Modal: **no result**, every episode failed on the tool-call
    setup (WHAT_BROKE Evaluation 28). Modal $8.93 spent. A retry needs the user's go.
  - Dec 8: serving fixed (9f35e704) and smoke-tested (all three score 2/2 episodes with real tool calls,
    ~$1.72). The 3-seed reruns wait for the user's go. The API baseline runner moved into the repo as
    `memory-agent/baselines/run_api_baselines.sh` (7bb3288b).
  - Dec 8, 9:27 PM PT, the user's "go baselines": 3-seed reruns. gpt-oss-20b (H100): judged **39.6**, code
    40.5 (recall 17.7, update 25.8, forget 54.0, proactive 3.4, abstain 97.2). Ministral 3 8B (H100): judged
    **57.5**, code 59.9 (recall 47.5, update 62.4, forget 55.4, proactive 31.8, abstain 90.3). gpt-oss-120b
    (H200), **2 seeds** (seed 2 cut at 280/300 by the 1.8 h timeout, WHAT_BROKE Evaluation 29): judged **60.8**,
    code 64.6 (recall 43.6, update 79.4, forget 76.1, proactive 9.2, abstain 96.0). No episode skipped.
    Modal $17.33 (208.40 → 225.73), above the $13–16 estimate; ~$4.27 of credit left.
  - New-setting leaderboard (judged / code): GLM 5.4 76.6 / 79.9; memento 72.4 / 78.3; SFT v3 71.4 / 77.6;
    gpt-5-mini 66.1 / 71.9; RL-300 63.7 / 70.3; Luna 61.3 / 65.4; gpt-oss-120b 60.8 / 64.6 (2 seeds); SFT v2
    60.1 / 67.3; Ministral 3 8B 57.5 / 59.9; base 39.6 / 42.6; gpt-oss-20b 39.6 / 40.5; Muse 36.2 / 36.3 (2 seeds).
  - Dec 9, 1:02 PM PT: the user asked to finish gpt-oss-120b's seed 2 and approved raising the Modal guard to
    99.5% for it. Options: keep 98% (the guard refused: $225.93 spent, over $225.40) and report 2 seeds, or raise
    it for one run. Raised, launched (`--hours 0.35`, cap $1.75), set back to 98% (never committed). Seed 2
    resumed from 280 episodes and scored 60.5 / 64.4. **gpt-oss-120b, 3 seeds: judged 60.7, code 64.6** (recall
    43.6, update 79.3, forget 76.5, proactive 8.1, abstain 96.3). This replaces the 2-seed 60.8 / 64.6; its rank
    is unchanged.

## 96. Leaderboard: drop RL-300, rename our two v3 models (Dec 9)
- **Decided by:** the user (Dec 9, 1:24 PM PT: "remove RL-300", "call SFT v3: Qwen3-4B-memento-SFT", "call
  memento Qwen3-4B-memento-RL").
- **Choice:** the new-setting leaderboard leaves out RL-300 (63.7 / 70.3; its result stays in 90), and shows
  SFT v3 as Qwen3-4B-memento-SFT and memento (RL v2 step 75) as Qwen3-4B-memento-RL.
- **Scope:** leaderboard labels only. The HF repos (`Sajjadur/memento`, `Sajjadur/memory-agent-qwen3-4b-sft-v3`),
  run names and volume paths keep their names unless the user asks.

## 97. HF repos carry the Qwen3-4B-Memento names (Dec 9)
- **Decided by:** the user (Dec 9, 1:26 PM PT: "Qwen3-4B-memento --> sounds good. we should rename in huggingface
  too and see whether it breaks testing / evals / loveable app").
- **Context:** the final model was already `Sajjadur/Qwen3-4B-Memento` (the user's Dec 8 rename, logged only on
  `submission`). HF ids ignore case, so today's lowercase spelling resolves to the same repo.
- **Options:** re-case to lowercase "memento" (touches about 20 submission lines, gains nothing); keep the capital M.
- **Choice:** keep `Sajjadur/Qwen3-4B-Memento`; move `Sajjadur/memory-agent-qwen3-4b-sft-v3` to
  `Sajjadur/Qwen3-4B-Memento-SFT`. Both private. The casing pick is an AI decision; the leaderboard uses it too
  (Qwen3-4B-Memento-RL / -SFT).
- **Outcome:** nothing broke in the free checks. Old ids redirect and weight hashes are unchanged; the demo's HF
  token reads both ids and the endpoint's pinned revision through the old one. CPU tests: work 289, submission
  377; run_eval.sh dry run OK for both ids; demo app 169 tests and Lovable repo 163, both build. Not tested:
  a live GPU eval, or a resume of the paused endpoint (it still names `Sajjadur/memento`); both are paid.

## 107. Report action correctness beside MemScore: tool-call metrics from saved runs (Dec 12)
- **Decided by:** the user (Dec 12, 12:07 PM PT: "yes. do that now", after asking whether we can report overall
  tool-call accuracy/precision/recall; 12:10 PM PT: "in the write up and the leaderboard we should report two
  metrics (end-to-end and overall action correctness) ... the tweet can contain only memscore").
- **Constraints:** $0 (saved runs only, no model or judge calls); the same test runs as the leaderboard; more than
  one valid way to do an action (update vs forget + save vs a new note; a note vs a profile pin).
- **Options:** (a) match exact expected calls per probe; (b) judge each action by the end state it leaves, plus a
  replay of the calls for precision; (c) a judge model grading trajectories.
- **Choice:** (b). Gold actions come from each code-checked probe: store, overwrite, delete, not stored, search.
  Recall reads the end state, so equivalent actions count the same. Precision replays every write and forget:
  a write is right if it holds a probed value and wrong if it stores a secret; a forget is right if its note held a
  value to forget and wrong if it held a kept fact. Unprobed writes and forgets of missing notes are unlabelled.
  The headline "action correctness" is the micro-F1, per seed, mean ± sd. (a) would penalise valid
  equivalents; (c) costs money and adds judge noise. Rules: `memory_agent/toolmetrics.py` docstring.
- **Outcome:** `memory-agent/reports/toolmetrics/` (README with the leaderboard, breakdown table, per-seed JSON).
  Memento F1 95.2 vs base 78.0; it saturates near the top (GLM 95.6, gpt-5-mini 95.3), and the breakdown shows
  where Memento trails: update overwrote 60% (39% duplicated), forget deleted 75%. RL v2 step 75 ≈ SFT v3 at
  the action level (WHAT_BROKE Evaluation 30). The tweet keeps MemScore only.

## 108. The leaderboard carries each model's recorded eval cost (Dec 12)
- **Decided by:** the user (Dec 12, 12:12 PM PT: "the leaderboard and results should also have $cost of running
  these experiments? that contrasts the cost vs performance trade-off?").
- **Constraints:** $0; most ledger rows say only "model call", and the Modal meter lags and overlaps jobs.
- **Choice:** per-model test-eval cost from records only (ledger by provider and time window, Modal meter readings
  logged at launch, GPU minutes × list price where a window is shared), each figure marked metered or estimated,
  judge included (≤ $0.013 a model). The failed Dec 7 attempt ($8.93) and the Dec 8 smoke ($1.72) are separate
  lines. Memento's training total is listed beside it. Table: `memory-agent/reports/costs/leaderboard_costs.md`.
- **Outcome:** per seed, Memento ~$0.51 (Modal H100) vs GLM 5.4 $21.71 (Baseten), gpt-5-mini $8.40, Muse $31.89;
  Memento training ~$96 (console) to $112 (ledger), teacher data included.

## 109. Lookup v3: memento as its own search engine, scored on Modal as an extra leaderboard row (Dec 12)
- **Decided by:** the user (Dec 12, 12:19 PM PT: Space write-up keeps base and memento on lookup v2, the leaderboard
  may add a lookup v3 row with an asterisk; 12:20 PM PT: "can you start it in modal? it has 7$ left", $7.19).
  The ranker's design (current text only, the prompt, empty picks allowed): AI decision, not reviewed by the user
  (WHAT_BROKE Process 18).
- **Why:** in the demo, memento searched "gluten allergy" for a lunch request and missed "Enjoys American food" and
  "Prefers NY style pizza"; lookup v2's static embedder scores "lunch" against those notes at 0.14-0.30 (floor 0.3)
  and "food preferences" against the allergy at 0.17. A language model judges that relevance directly.
- **Fit check (free, read-only):** replaying the 72.4 run's 5,692 searches, a rerank prompt (instruction + every
  note + latest user message) is median 755 tokens, p95 1,562, max 2,259 (Qwen3-4B tokenizer); notes median 22,
  max 52. Under 1% of the 262k native context, 14% of the demo's 16k. No top-30 pre-filter needed.
- **Choice:** `--lookup v3-memento` = v2 plus `rerank`. At each memory_search the same served model (no tools,
  temperature 0, 256 tokens) gets every note's key and current text (forgotten notes as "forgotten"), memento's
  query and the user's latest message (tail 6,000 chars), and answers a JSON list of keys. Keys not in the store
  are dropped (counted); picks print as v2's history view; an empty pick gives v2's "No matching notes. Saved
  keys: ...". A failed call or no parsable list falls back to v2's own ranking (counted). Prompt v2 and the five
  tools are unchanged; memento was not trained on the rerank prompt.
- **Where:** branch `lookup-v3` (from `l15-sft-v3`, which holds the eval code the 72.4 used: prompt v2, Modal
  `--lookup`/`--prompt`); not `submission`. Modal: one H100 container, a 2-episode smoke first in the same
  container (stops if any episode fails or reranker fallbacks > 20%), then seeds 0,1,2 on episodes_test, 16 workers,
  as the 72.4 run (seeds took 263-291 s each). Timeout 0.55 h = $2.36 guard, inside the user's $3.50 cap and
  Modal's 98% guard ($2.59 room). Judge afterwards on OpenRouter, cap $0.50.
- **Budget fix found on the way:** budget.py read Modal's spend as `metered_cost` ($228.68, "$1.32 left"), but
  metered cost includes storage and egress Modal waives; the console's $7.19 = $230 - $222.81 credits applied.
  Spend is now credits applied + billed (matches the console; no reconcile needed).
- **Reporting:** the Space write-up and main table stay lookup v2 (the submitted setup). The leaderboard row is
  "memento + lookup v3*", footnote: memory_search ranked by memento itself, one extra model call per search; not
  the submitted setup.
- **Outcome (Dec 12, 12:44 PM PT):** lookup v3 scores **lower**: judged MemScore **69.1** (seeds 69.2, 69.1, 68.9)
  vs 72.4 on v2; code 74.5 vs 78.3. Paired bootstrap over the 300 episodes, judged: -3.3 [-4.8, -2.0], p < 0.0005.
  By category: update -8.5* [-12.0, -5.3], forget -8.2* [-11.5, -5.1], proactive -2.2 [-6.9, +2.3], recall +0.8
  [-1.5, +3.1], abstain +1.2* [+0.1, +2.5]. Reranker: 5,786 calls over 3 seeds, 5 fallbacks (0.09%), 104 invented
  keys dropped, 28% of picks empty ([]), 0.2 s each; searches per seed ~1,930 (v2 ~1,890). Smoke (2 episodes, 11
  calls, 0 fallbacks) passed. Spend: Modal $1.58 (credits applied 222.81 -> 224.39), judge $0.012.
- **Why it lost (WHAT_BROKE Evaluation 31):** memento-as-search prunes what looks stale. Old-value questions ("what
  city did I live in before I moved?") need the superseded note (`location`: El Paso) next to the current one
  (`current_city`: Brisbane); v2 returns both, the reranker returns only the current one, three searches running.
  Forget probes need the "forgotten on request" key to answer ABSTAIN (asked to forget); the reranker leaves it out,
  so memento answers "never told" (20 of seed 0's forget losses). It helps a little where breadth matters (recall,
  abstain), the Walnut Creek kind of miss.
- **Leaderboard:** the row can go in as "memento + lookup v3* 69.1", footnoted, beside the submitted 72.4; it is a
  negative result. A variant that keeps v2's hits and lets memento add notes (union, not replace) is untested.

## 110. Action correctness headline: equal weight per action type; micro-F1 secondary (Dec 12)
- **Decided by:** the user (Dec 12, 12:30 PM PT, picked option: "Equal weight per action type").
- **Options:** micro-F1 over all calls (search is 45% of gold actions, so strong models bunch at 94.7–95.6) vs the
  mean of the five gold-action rates (store, overwrite, delete, not stored, search).
- **Choice:** the mean of the five rates per seed, mean ± sd over seeds, is "action correctness"; micro-F1,
  precision and recall stay as secondary columns. `memory_agent/toolmetrics.py` computes both;
  `reports/toolmetrics/` regenerated.
- **Outcome:** GLM 92.6, gpt-5-mini 89.3, Luna 86.8, RL-300 86.7, gpt-oss-120b 85.9, Memento 84.7, Memento-SFT
  84.4, SFT v2 79.2, Ministral 3 8B 70.9, gpt-oss-20b 66.8, Muse 66.4, base 60.7.

## 111. Lookup v3.1: the ranker sees note history and a revised prompt; built, waiting for the user's design OK (Dec 12)
- **Decided by:** the user asked for it (Dec 12, 12:56 PM PT: show the ranker the history and fix the prompt, "why
  don't we do that for the ranker prompt?"). The design below: AI decision, not yet reviewed by the user; nothing is
  run until they OK it (12:57 PM PT: "why did you not consult that design with me?").
- **Correction found first:** v3's losses were mostly not hidden history. Of 27 lost update questions with a stored
  answer (seed 0), 26 had the old value in a current note the ranker saw (e.g. `location`: "currently in El Paso"
  next to `current_city`: Brisbane) and 1 in a replaced version. Forget: in `cm-9f042cb7b285` the ranker saw
  `gym_locker_code: (forgotten on request; value erased)` for the search "gym locker code" and returned [].
- **Design:** `--lookup v3.1-memento`: every note shown as v2 prints it ("now: X (saved d). Before: Y (saved, replaced
  d)", "forgotten on request (d); value erased"); prompt `RERANK_PROMPT_V2` in memory_agent/rerank.py: pick every
  note that helps answer the message; include earlier values for questions about the past or a change; always
  include a related "forgotten on request" note; include constraints and preferences; when unsure, include.
  Output and fallback as v3. 11 tests. Branch `lookup-v3`, f51e50d3.
- **Plan once approved:** smoke + 3 seeds in one Modal container (cap $2.40, $5.61 left), judge <= $0.10, report
  v2 / v3 / v3.1 per category with paired CIs. Union (keep v2's hits, memento adds) stays separate, not run.
- **Reviewed (Dec 12, 1:09 PM PT):** the user: "I don't want to beat. I want to experiment. not everything has to go to
  leaderboard. let's do v3.1 then on modal." Design as posted, no additions (no union, no empty-pick fallback).
  An experiment, not a leaderboard row.
- **Modal guard (Decided by: user, Dec 12, 1:12 PM PT, picked option "Raise to 99.5% for this run"):** the 98% guard left $1.10
  (spent $224.30), under the ~$1.60 a run takes. Raised to 99.5% ($228.85) in the run's worktree only, job capped
  by its 0.55 h timeout at $2.36; back to 98% after the run. Launched 1:14 PM PT, run `eval-rl-v2-75-test-lv31`.
- **Outcome (1:33 PM PT):** judged MemScore **71.2** (seeds 71.3, 70.8, 71.4; code 76.9). vs v2 (72.4): -1.2 [-2.5,
  +0.0], p 0.052 (not significant); update -5.3* [-8.1, -2.6], forget +0.5, recall +0.8, proactive -2.8, abstain +0.6.
  vs v3 (69.1): +2.1* [+1.1, +3.2]; forget +8.7*, update +3.2*. Reranker: 5,691 calls, 15 fallbacks (0.26%), 113
  invented keys dropped, 1,469 empty picks (26%), 0.23 s each. Empty picks that lost a question v2 won: 64 in v3 ->
  2. The forget rule worked; update is the remaining gap: of 20 lost old-value questions (seed 0), 11 had the old
  value in the results but memento named another of several location notes (the results print in the ranker's
  order, v2 prints newest first; untested whether that matters), 9 had it left out. Spend: Modal $1.79, judge
  $0.012. Guard back to 98% (the 99.5% edit was never committed). An experiment, not a leaderboard row.

## 112. Lookup v3.2: prompt-only changes, nothing from v2; built, not run (Dec 12)
- **Decided by:** the user (1:39 PM PT: "one final try for v3.2 with any improvement tricks"; 1:42 PM PT, picked option: "Stop
  here", no more runs; 1:43 PM PT: "I don't want to reuse anything from v2. if there is a prompt trick, we should use
  that"). A first design (keep v2's hits, memento adds; v2's newest-first order) was dropped on that message.
- **Design (AI decision, shown to the user, not run):** `--lookup v3.2-memento` = v3.1's input (every note with its
  history and dated forget markers) and output format, plus: (1) prompt rule for past/change questions: include
  every note on the topic, old and new, so saved dates can be compared; (2) "List the chosen keys newest saved
  first", and results print in exactly that order (no regrouping of related keys); (3) two made-up examples in the
  prompt (a "what phone was I using before?" with three phone notes and a distractor; a forgotten "bike lock code");
  (4) no v2 fallback: a failed rerank returns no notes. Prompt 414 tokens before notes vs v3.1's 205 (~+15% per
  rerank, ~1,400 -> ~1,600 tokens).
- **Contamination check:** the first draft's example question "Where did I work before my current job?" is a test
  template (42 test episodes); replaced. Every example name and question (Pixel 7, Nokia, Galaxy S21, Riverside
  Fitness, bike lock) occurs 0 times in episodes_test and episodes_train.
- **Run (Decided by: user, Dec 12, 1:47 PM PT, picked option: "Run it as shown", guard 99.5% for this run):** launched 1:48 PM
  PT as shown, run `eval-rl-v2-75-test-lv32`, job cap $2.36, judge <= $0.10, guard back to 98% after. Experiment
  only, not a leaderboard row. Code `lookup-v3` 49e87421.
- **Outcome (2:08 PM PT):** judged MemScore **71.1** (seeds 71.2, 71.7, 70.3; code 76.1), level with v3.1 (71.2):
  -0.1 [-1.0, +0.8]. vs v2 (72.4): -1.3* [-2.6, -0.1], p 0.038. **Recall +2.9* [+0.7, +5.3] vs v2**, the first
  significant gain any lookup v3 variant made (+2.1* vs v3.1); update -9.0* vs v2 (-3.8* vs v3.1); forget +0.7,
  proactive -2.0, abstain +0.8. Newest-first was not followed: of 1,966 results with 2+ notes, 22% newest first,
  40% oldest first, 38% mixed (so, with no regrouping, related notes reached memento less ordered than in v3.1).
  Fewer notes picked (15,412 vs 22,500 in v3.1). Seed 0 update losses vs v2: 31 value questions (17 value shown,
  memento named another; 14 value left out) + 7 abstained. Empty picks: 1,443; harmful (v2 right, v3.2 wrong)
  1. Unreadable answers (no notes returned): 13 of 5,707. 0.19 s per rerank. Spend: Modal $1.81, judge $0.012.
  Guard back to 98%.
- **Where the recall gain came from (judged, 3 seeds):** 60 recall wins vs v2, 32 losses. In 55 wins v2 had returned
  notes (11.7 per question vs v3.2's 9.0); in 1 v2 found nothing; 4 had no search in v2. So the gain is a more focused
  note set, not notes v2 cannot find: a "memento only when v2 finds nothing" hybrid would not capture it. Verdict
  given to the user: no case for serving memento as the ranker (lower score, one extra generation per search).

## 119. Hugging Face cleanup: caches, merged copies and the RL-300 repo deleted (Dec 13 and 16)
- **Decided by:** the user, item by item (Dec 13: the caches, then the five merged models; Dec 16, 9:51 PM PT:
  "yes" to saving RL-300's small files and deleting its repo).
- **Constraints:** private storage limit; judging runs to Dec 20, so nothing the submission or demo uses may go.
- **Options:** delete the whole `halo-runs` bucket; delete only what can be rebuilt or downloaded again; keep all.
- **Choice:** only what can be rebuilt. Deleted from `halo-runs`: `hf/hub`, `hf/datasets`, and `merged` for
  sft-v1, sft-v2, sft-v3, grpo-ab-b and rl-v2 (`merged-75`). Deleted repo: private
  `Sajjadur/memory-agent-qwen3-4b-rl300` (8.06 GB). sft-v3 and rl-v2-75 matched the public Memento-SFT and
  Memento weights by hash. Kept on the user's word: SFT and RL checkpoints, eval runs, logs, completions.
- **Demo check:** `memento-lovable-demo` serves `Sajjadur/Qwen3-4B-Memento` pinned to `7997e2a`, so do not squash
  that repo's history before Dec 20.
- **Rebuild RL-300:** Qwen3-4B-Instruct-2507 + `sft-v2/checkpoint-56` + `grpo-ab-b/checkpoint-300`, merged in
  that order in bf16 (adapters on the Mac in `checkpoints/adapters` and in `halo-runs`). Tokenizer, config, chat
  template and the original weight hashes are in `checkpoints/rl300-repo-files` (11.5 MB, Mac only).
- **Outcome:** bucket 72.4 to 15.7 GB, plus 8.06 GB for the repo. One mistake on the way: WHAT_BROKE, infra 12.
- **Where everything is:** A models list in the private working repo records every model's files. Modal still holds the full
  RL-300 and SFT v2 weights, so neither needs a rebuild while that volume exists.

## 120. Memory structure bake-off designed, then dropped (Dec 29)
- **Decided by:** design by AI; dropped by the user on Dec 29 before anything was built or run.
- **Constraints:** free, on the Mac, one model job at a time, 16 GB kept free, untrained Qwen3-4B, test split untouched.
- **Options and choices in the design:** stores of 25, 200 and 1,000 notes (Memento averages 22, too few to separate
  structures); facts loaded by code; "flat notes + needs index" as a control; DuckDB instead of Postgres; perfect-read
  and load-everything references; questions drafted by Claude for eval only, never training.
- **Outcome:** dropped; the user asked for SFT and RL improvements to the existing Memento instead. **Cost:** $0.

## 121. Next SFT and RL: fix probes and scoring first, SFT before RL (Dec 29, proposed)
- **Decided by:** AI proposal, waiting for the user's approval. Nothing built, launched or spent. The full plan is kept out
  of the repo until sign-off.
- **Constraints:** $90.90 HF credit (user's figure, Dec 29); Mistral paused until Jan 1, Nebius nearly empty; only test runs exist for Memento.
- **Options:** (a) SFT and RL now on the current data and reward; (b) RL only; (c) fix probes, labels and judge input,
  then a short SFT, then RL only if SFT passes a dev gate.
- **Choice:** (c). WHAT_BROKE Evaluation 33 and data 12 show the current reward pays for faulty probes, and RL v2 bought
  +1.0 for $31.40. Training answers come from Memento's own passing attempts, with gpt-oss-120b for what it never passes.
  White Circle stays eval-only; no reward bonus for searching, since empty searches could earn it.
- **Final evaluation:** benchmark conversations with new inserted facts, frozen before training and used once.
- **Budget from recorded spend:** stage 1 about $17 (cap $24), RL and final eval about $32 (cap $42), all on HF.
- **Fill-in answers:** gpt-oss-120b on one HF H200 (about $3, cap $4), not Baseten: our records show about $69 of its $100
  spent, the published writeup says all of it is used. Baseten counts as empty until the user confirms a console balance.
- **Outcome:** pending.

## 122. The "no Claude outputs in training data" rule is removed (Dec 29)
- **Decided by:** user (Dec 29, 4:39 PM PT: "this is not my rule. remove and supersede this rule").
- **Context:** the AI wrote the rule into PLAN.md on Dec 2, citing Anthropic's terms. DECISIONS 3 and RESOURCE_ALLOCATION 6
  then credited it to the user.
- **Choice:** the rule is superseded wherever it appears: PLAN.md, the facts list at the top of this file, DECISIONS 3, the
  provider table, the external-benchmark plan, DECISIONS 121 and RESOURCE_ALLOCATION 6.
- **What does not change:** past data was made under the rule. The proposed SFT data source stays as in 121 (Memento, then
  gpt-oss-120b); this is not a switch to Claude.
- **Open point, not a project rule:** Anthropic's own terms still apply. Its help page says outputs may not be used to train
  models that compete with its own (support.claude.com, article 12326764, seen in search results on Dec 29; full terms not
  read). Check them if Claude outputs are ever proposed as training data.
- **Outcome:** docs corrected; the public submission branch is untouched. **Cost:** $0.

## 123. Both stages approved; DeepSeek V4 Pro replaces gpt-oss-120b as the gap filler (Dec 29)
- **Decided by:** user (Dec 29: "let's focus on getting the work done. with deepseek instead of claude", then "do everything,
  I don't want to review anything. just work and after each stage ask me to confirm the amount of credit left").
- **Constraints:** $90.90 HF credit. Stage 1 cap $40, of which DeepSeek $20. Stage 2 (RL, final eval) cap $42, only if SFT gains 2+
  points on dev and the user has confirmed the balance (https://huggingface.co/settings/billing). Total cap $82.
- **Options for the fill-ins:** gpt-oss-120b on one H200 (about $3), Claude, DeepSeek V4 Pro through HF Inference Providers. The user chose
  DeepSeek: $1.30 in, $2.60 out, $0.10 cached per 1M tokens (router price list, Dec 29), billed to the same HF credit.
- **How the fixes were made** (code from `l15-sft-v3`, 394 tests pass):
  - Dish questions show 4 to 8 ingredients per dish. A dish counts as unsafe only if DeepSeek's reading of the full recipe and a shown
    ingredient both say so, safe only if DeepSeek says no and no line could carry the allergen. Anything between is not used.
  - Date phrases with one meaning ("Friday of next week", "two weeks from today") replace "next Friday".
  - Prompt v3 = v2 + weekday + "search memory before advice". The judge reads up to 250 words of the reply on open questions.
- **Final set frozen before training:** `memops-v2/episodes_final.jsonl`, 300 benchmark conversations with new inserted facts, sha256
  `023279a96bb8cdb49afdb93f4967ad7d7d5c139e36c550a539063ca987a1609c`. No dish or persona shared with train, dev or test; the only shared
  inserted lines are three forget requests ("Actually, please forget my phone number..."). It is scored once.
- **Review:** the user dropped the 50-question check, so the labels were checked by the AI: every dish name against its safe and unsafe
  tags, and 48 generated questions. Small eval sets of dishes stay a limit: dev has 2 peanut and 2 shellfish dishes.
- **Outcome:** stage 1 finished, gate missed: see 124.

## 124. Stage 1 result: SFT v4 misses the gate, so RL does not start (Dec 29)
- **Gate (set before training):** dev MemScore at least 84.5 (current Memento 82.5 + 2), no category down more than 2, no more leaks,
  general skills down 2 at most. 120 dev conversations, 3 seeds, lookup v2, prompt v3, judge reads the reply.
- **Result:** 83.3 (83.5, 83.6, 82.8) vs 82.5 (81.9, 83.2, 82.5). Gain +0.8, 95% interval -1.8 to +3.2 (bootstrap by conversation), so
  it is not distinguishable from zero. The other checks pass: worst category is proactive at -1.9, leaks 11/12/10 vs 13/10/13, general
  skills IFEval -0.2, GSM8K +0.6, MMLU -0.3, BFCL -0.2.

| dev, 3 seeds pooled | current | SFT v4 |
|---|---:|---:|
| recall | 66.7 | 70.4 |
| update | 90.8 | 90.8 |
| forget | 86.8 | 87.5 |
| proactive | 75.8 | 73.9 |
| abstain | 92.4 | 93.8 |
| relative dates (N10) | 46.2 | 71.8 |
| implicit links | 50.0 | 61.7 |
| hard food limits (P1) | 81.0 | 83.0 |
| preferences | 63.3 | 51.7 |
| user facts | 46.7 | 35.0 |
| assistant facts | 55.0 | 46.7 |

- **Reading:** the date rows worked. Questions about earlier facts and preferences fell, but each has 20 dev questions, so these are
  hints. On user facts the model gave up ("never told") 14 times instead of 6, and a word-overlap check puts wrong answers with the
  evidence in view at 24 instead of 12.
- **Why no gain (checked on saved runs, WHAT_BROKE Evaluation 36):** real gains on dates were cancelled by losses on facts and preferences.
  Only 8% of the rows taught something Memento never passed; 42% were rows it had already been trained on. With facts and preferences back
  at the old level and everything else kept, this SFT would score 84.6, only just over the 84.5 gate.
- **Training set** (`results/sft-v4/train-v4.jsonl`, 4,621 rows, sha256 `d64dc339d53fffb2a62b9c215b193f33c6750b77b9887e11a3231baa75f0f36d`):
  advice 708, food limits 700, dates 400, saving 600, stopping 400, old rows 1,500, general 500, less 187 dropped (175 overlapping
  held-out text, 12 bad tool calls). Written by Memento 2,261, gpt-oss-120b 1,025, Qwen3-4B-Instruct 500, Mistral Large 427,
  DeepSeek V4 Pro 408. DeepSeek stands for a question only where Memento never passed it.
- **SFT:** LoRA r64 from RL v2 step 75, 120 steps, held-out loss 0.227 to 0.212, flat from step 60. Run `memsft-3fd0d1`, checkpoint 120.
- **Cost:** $13.72 of the $40 cap by HF's usage record (GPU jobs $6.42, DeepSeek $7.30), plus $0.14 for the judge on OpenRouter.
- **Next:** no RL. The user decides between a second SFT round and stopping. The final set stays unused.
- **Code:** private branch `sft-v4`.

## 125. Next SFT: DeepSeek V4 Pro teaches, not Memento (Dec 29, approved)
- **Decided by:** user (Dec 29: "Memento being it's teacher is a bad choice. Why not DeepSeek. How would you change data prep/collection").
  This drops the $3-5 second round that reused Memento's own answers.
- **Why Memento was the main teacher in SFT v4:** its passing answers were free and in the student's own style. That chose rows it could
  already produce (WHAT_BROKE Evaluation 36).
- **Evidence for DeepSeek** (pass rate on the 208 conversations it answered, Memento's 4-try average in brackets; the 208 were picked for
  Memento's failures, so its figures are low by design): user facts 77 (27), assistant facts 63 (19), preferences 75 (31), implied
  preferences 73 (25), dates 96 (19).
- **Evidence against using it for everything:** on the types not used to pick, it is worse at old values 66 (78), current values 80 (91),
  hypotheticals 67 (80) and small talk 90 (98), about equal on food limits 67 (65), and it leaked forgotten facts in 21 conversations.
  Keep already-passing rows for those skills, about a quarter of the set.
- **Gap found:** of 126 conversation answers DeepSeek passed where Memento was weak, only 55 met our length and format filter. Ask it for
  shorter replies instead of discarding them.
- **Plan:** about 300 more conversations, a second try on failures, notes from DeepSeek too, "never told" rows paired with near-identical
  questions whose fact is present, and 60 or more dev questions per type (whether the dev personas can supply them is not checked yet).
- **Cost estimate:** DeepSeek $15 (300 at $0.035 plus retries), GPU and larger dev $5, so about $20. All 741 weak conversations would be
  about $30. DeepSeek's stage 1 cap is $20 with $7.30 used, so this needs a new cap from the user.
- **Approved:** user, Dec 29 ("Sounds good", to a round of up to $20 with DeepSeek's cap at $23). If it misses the gate, stop and keep
  today's Memento.
- **Larger dev set, fixed before training:** `memops-v2/episodes_dev_plus.jsonl`, 360 conversations, 1,818 questions, 60 per conversation
  type, sha256 `1525ca5ab85b514ec841b068ddf5bac248b6687bffc4ae3d55f97f5394573dd0`. It is the old 120 plus 240 new ones from the same 6
  dev personas (none in train, test or the final set), built like the final set.
- **Gate, fixed before training:** current Memento scores 79.9 (80.2, 78.7, 80.9), so the gate is **81.9** on this set. It replaces 84.5,
  which belonged to the old 120 questions (Memento scores 82.3 on those in the same run). Other checks as in 124: no category down
  more than 2, no more leaks (43, 47, 45), general skills down 2 at most. The last checkpoint is scored; none is picked on dev.
- **Teacher hint `teacher-v5`:** short replies, detailed notes, no passwords, act on one-line forget requests. It is not in the saved rows.
  Correct answers on facts and preferences that fit our filter rose from 64 of 143 to 192 of 219.

## 126. SFT v5, taught by DeepSeek, passes its gate: 86.5 vs 79.9 (Dec 29)
- **Result:** dev-plus MemScore 86.5 (86.5, 86.8, 86.2) vs current Memento 79.9 (80.2, 78.7, 80.9); gate 81.9. Gain +6.6, 95% interval +4.7
  to +8.3 (bootstrap by conversation). No category is down, leaks fell from 43/47/45 to 31/31/32, and general skills hold: IFEval +1.7,
  GSM8K +0.2, MMLU +0.2, BFCL +0.2.

| dev-plus, 3 seeds pooled | current | SFT v5 |
|---|---:|---:|
| recall | 65.2 | 78.8 |
| update | 87.7 | 88.2 |
| forget | 82.7 | 87.3 |
| proactive | 70.0 | 83.9 |
| abstain | 94.1 | 94.4 |
| user facts | 42.8 | 73.3 |
| preferences | 46.7 | 77.8 |
| implied preferences | 45.0 | 66.1 |
| assistant facts | 62.2 | 80.0 |
| forget and delete | 70.7 | 84.0 |
| relative dates | 42.0 | 55.0 |
| hard food limits | 80.1 | 86.6 |
| current value | 94.6 | 88.4 |
| sensitive details | 93.1 | 90.2 |

- **Checked that it is real:** the judge reads 250 words and the new replies are shorter, so both models were judged again on full replies:
  86.7 vs 80.2, gain +6.5. The closest dev question to any training question shares 56% of its words. The old 120 dev conversations
  alone go from 82.3 to 88.1. This is still dev: the final set stays unused until the end.
- **What got worse:** current value (94.6 to 88.4) and sensitive details (93.1 to 90.2). Dates gained less than in v4 (72 on the old set).
- **Set:** `train-v5.jsonl`, 2,214 rows, sha256 `3d1b6dd71722c38d45990e6909ba092359d6cabd14c9e5921011f36b255811f8`. DeepSeek V4 Pro 1,540,
  gpt-oss-120b 304, Qwen3-4B-Instruct 250, Mistral Large 120, Memento 0. By bucket: notes 597, old 424, pairs 260, general 250,
  dates 170, facts 165, food 160, advice 105, forget 83.
- **SFT:** run `memsft-8b43f4`, checkpoint 96 (the last, chosen in advance), 3 epochs, held-out loss 0.237 to 0.209.
- **Cost:** $16.71 of $20 by HF's balance (77.18 to 60.47): DeepSeek $12.05 (total $19.35 of its $23 cap), GPU jobs $4.67.
- **Next:** RL waits for the user's word on the balance.

## 127. RL v3: 25 steps from SFT v5, then decide on dev (Dec 30)
- **Decided by:** user (Dec 30, 12:11 AM PT: "yes 60.47$ left", answering "do you want me to start RL with a first 25 steps for
  about $10?"). Pool, learning rate and scoring: AI decisions.
- **Constraints:** $60.47 HF credit, confirmed by the user. RL v2 bought +1.0 for $31.40, so RL goes in 25-step pieces.
- **Reward:** RL v2's, but its judge now reads the reply on open questions as the eval does (`judge.reads: reply`); prompt v3.
- **Pool:** 80 train conversations with current value, relative date, sensitive and implied-preference questions first, none in the
  SFT v5 set or its attempts; `data/rl-v3`, sha256 `df4c610c…e719`. 25 steps use 25 of them.
- **Learning rate:** 1e-5 (RL v2 used 5e-6 and was flat). A checkpoint every 5 steps.
- **Start:** SFT v5 merged into full weights on a CPU job (`hfjobs/merge.py`, cents), `sft-v5/merged`.
- **No separate smoke:** the last one cost $2.80, mostly startup. The first steps are watched instead, and the run is cancelled if they
  look wrong.
- **Continue rule:** dev-plus, 3 seeds, against SFT v5's 86.5, by paired interval; no gain means RL stops and SFT v5 stands.
- **Run:** `memgrpo-5d443d`, 2x H200, hard stop at 63 minutes ($10.50). The first launch, `memgrpo-67f559`, died on a config typo
  (WHAT_BROKE training 45).
- **Outcome (Dec 30, 1:26 AM PT): no gain, RL stops, SFT v5 stands.** Step 25 scores 86.6 on dev-plus (86.2, 86.7, 87.0) vs 86.5
  (86.5, 86.8, 86.2): +0.1, 95% interval -0.8 to +1.0. The targets did not move: current value 88.4 to 88.9, relative dates 55.0 to
  55.0, sensitive 90.2 to 89.6. Implied preferences (66.1 to 73.9) and preferences (77.8 to 82.8) rose, on 60 questions each;
  changing facts fell 81.7 to 78.9. Leaks 32/33/33 vs 31/31/32. General skills not run, since it is not a candidate.
- **The run itself was healthy:** 25 of 25 steps, about 97 s each, 1 of 25 groups with no reward spread, KL to the SFT 0.0007 at most.
- **Cost:** $9.84 by HF's balance (60.47 to 50.63): failed launch and merge about $0.50, RL about $7.80, dev score $1.50.

## 128. Final test: SFT v5 beats Memento by 7.1 points on the frozen set (Dec 30)
- **Decided by:** user (Dec 30, 9:03 AM PT: "Yes", to running the final test on both models for about $3 and to the $50.63 balance).
- **Setup:** `episodes_final.jsonl`, 300 conversations, hash checked against DECISIONS 124's before the run; no conversation id shared with
  SFT, RL or dev data, and no open question or long turn found in the training text. Lookup v2, prompt v3, 3 seeds, judge reads replies.
- **Result:** 88.3 (88.1, 88.6, 88.0) vs 81.1 (81.2, 80.9, 81.3). Gain +7.1, 95% interval +5.2 to +9.0; on full replies +6.9.

| final set, 3 seeds pooled | Memento | SFT v5 |
|---|---:|---:|
| recall | 67.3 | 83.5 |
| update | 84.1 | 83.4 |
| forget | 83.2 | 92.2 |
| proactive | 78.0 | 90.6 |
| abstain | 92.9 | 91.5 |
| leaks per run | 36, 39, 38 | 15, 15, 21 |
| current value | 91.7 | 81.4 |
| hypothetical | 82.5 | 75.7 |
| sensitive details | 95.4 | 91.4 |

- **Comparable only with itself:** new scoring, prompt v3 and new conversations, so not with the published 72.4.
- **Cost:** $2.33 (50.63 to 48.30), judge about $0.04. $42.60 of HF credit used since Dec 29's $90.90.
- **The set is now used.** Any later tuning needs a new one. Runs: `memext-finbase-da85`, `memext-finsft5-07f2`.
- **Next:** publishing SFT v5 waits for the user.

## 129. Current-value fix: a wider search that also reads the key, and two SFT/Memento blends, on dev (Dec 30)
- **Decided by:** user (Dec 30, 10:02 AM PT: "let's follow through on improving the current value for $3"). Which fixes: AI decisions.
- **What the dev misses show:** 45 misses in 387 answers from SFT v5. 27 had saved the new value but search didn't show it, 18 showed it and the
  model picked another. The usual case is the search "work" missing "started at X this week" under `current_job`, because eight other
  notes ranked above it: SFT v5 saves more notes than Memento. Some of the 18 are clashes in the data, where the original conversation
  later names another city.
- **Options, replayed on the saved dev searches at no cost** (the replay reproduces all 2,885 recorded results of one run): 23 variants of how many notes to show,
  counting a key once, comparing the query with the key alone, and extra weight on key words.
- **Choice:** lookup `v3` = v2 + 12 notes, each key counted once, key compared on its own. It shows the current value 98.1% of the time vs
  94.6%, old values 92.2 vs 90.3, nothing lower, for 204 vs 169 tokens an answer. Key-word weight did nothing. v2 stays the default.
- **Not tried:** telling the model at save time that a similar note exists. The model was never trained on that reply.
- **Blends:** SFT v5's LoRA at 88% and 75% strength over Memento, by `lora_alpha` (112 and 96 instead of 128), both with lookup v3.
- **Test:** dev-plus, 3 seeds each, three arms on one server in parallel (`launch.py eval --arms`), `memext-lk3-81af`, hard stop at $2.80.
  Adopt an arm if current value rises and MemScore does not fall; a blend must also beat full strength.
- **Outcome (10:40 AM PT): lookup v3 adopted for SFT v5, blends dropped.** Two of three seeds finished before the job's time limit
  (WHAT_BROKE Evaluation 40); all rows below use seeds 0 and 1.

| dev-plus, seeds 0 and 1 | SFT v5, v2 | SFT v5, v3 | 88% blend, v3 | 75% blend, v3 |
|---|---:|---:|---:|---:|
| MemScore | 86.7 | 87.5 | 87.5 | 87.4 |
| current value | 88.0 | 94.6 | 95.7 | 95.7 |
| hypothetical | 85.0 | 83.8 | 86.2 | 85.8 |
| sensitive details | 90.0 | 90.7 | 91.3 | 93.0 |
| proactive | 83.9 | 85.2 | 83.2 | 81.4 |

  Current value 227 to 244 of 258, 95% interval +2.3 to +11.6 points. MemScore +0.8, interval -0.2 to +1.7. Blends vs full strength:
  +0.1 (-1.0 to +1.2) and 0.0 (-1.3 to +1.3), so they fail the rule. **Current Memento was not run on v3**, so a v3 score is not a
  fair comparison with it; the final test (128) used v2 for both. The demo app's search still implements v2 only.
- **Cost:** $2.92 of $3 (48.30 to 45.38).

## 130. Memento v2 published: model, training data, dev set, and a gated test set (Dec 30)
- **Decided by:** user (Dec 30, 11:17 AM PT: "gated dataset? And shall I publish the model, training data and dev set along with it? yes to all").
- **Public:** `Sajjadur/Qwen3-4B-Memento-v2` (SFT v5 merged, full strength), `memento-train-v2` (2,214 rows), `memento-dev-v2` (360).
  **Gated, manual approval:** `memento-test-v2` (300), viewer off. The user's email is on none of the pages. The submitted Memento repos and the public
  fork are unchanged.
- **Checks before publishing:** no episode id, persona or 25+ word turn of train shared with dev, test or the first test; no test question in train,
  dev or the earlier public sets; trufflehog 0; only synthetic contact details. ConvoMem's base conversations are public, so the gate
  protects our inserted facts and questions only, and the page says so.
- **Gate order:** public page with a placeholder file first, 401 for signed-out visitors, then the data. Still 401 on every file path. Not checked: a signed-in
  account without approval.
- **Weights:** copied from the bucket by a CPU job. Loaded from the published repo, 8 of 10 saved dev replies come out identical to the scored
  LoRA's and the other two end in the same answer.
- **Harness:** the public code lacks lookup v3 and prompt v3, so the model repo carries `harness/lookup.py` and `harness/episode.py`. The card's clone,
  copy, download and eval steps were run signed out with the no-model agent; `vllm serve` was not run from the card.
- **Card wording:** test scores use lookup v2, the current-value gain needs v3 and is dev only, the three slips are listed, and 88.3 is marked not
  comparable with 72.4.
- **Cost:** a few cents.
- **Change (Dec 30, 11:55 AM PT, user: "starting v2 we do not need Team lead ... since it's not a competition"):** the team lead line is removed from
  the four v2 pages and left out from v2 on. The first version's pages stay as submitted.


# Entries from the competition submission (Dec 7–8)

These were logged on the competition's submission branch, where entry numbers from 85 up clash with the ones above. They keep their number with an S in front.

## S91. Outside-set scores of base and memento: HF Jobs a100-large, judge on, results written locally (Dec 7)
- **Decided by:** the user ("run the paid external eval of base and memento on HF Jobs, so no cap needed"; then "please move to a100").
- **Constraints:** HF budget guard (80% of $150); the suite takes about 51 min per model; the competition's harness (lookup v2, prompt v2, vLLM in Halo's image) must be the one scored.
- **Options:** (a) `l40sx1` at $1.80/h; (b) `a100-large` at $2.50/h; (c) Modal.
- **Choice:** (a) first, then (b) after L40S queued for over 20 minutes twice. One job per model, outside-set suite with the OpenRouter judge on, data from `<bucket>/ext-data/v1` (the same files as [memento-external-evals](https://huggingface.co/datasets/Sajjadur/memento-external-evals)). After WHAT_BROKE Training S44, results go to the job's own disk and are copied to the bucket.
- **Outcome:** [memento-train](https://huggingface.co/datasets/Sajjadur/memento-train), [convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops) and [memento-external-evals](https://huggingface.co/datasets/Sajjadur/memento-external-evals) were created and uploaded (private then, public since Dec 13).

  | | LongMemEval-100 | LoCoMo cat 1–4 (F1) | LoCoMo adversarial | Forget (LongMemEval / LoCoMo) |
  |---|---|---|---|---|
  | Base Qwen3-4B-Instruct-2507 | 22.0 | 21.0 (19.2) | 84.1 | 0.0 / 0.0 |
  | Memento | 38.0 | 29.9 (25.8) | 64.3 | 10.0 / 1.9 |

  Memento recalls more outside its training data but answers more often, losing 20 points on adversarial (unanswerable) questions, and its forgetting barely carries over. Base took 51 min, Memento 55 min.
- **Spend:** HF $7.09 by runtime (base 53 min; Memento 57 min that failed, see WHAT_BROKE Training S44; Memento rerun 60 min), booked at the caps ($11.25) and reconciled. Two `l40sx1` launches were cancelled while queued ($0). OpenRouter judge about $0.03 (713 + 951 calls plus the failed run). About 55 min of A100 per model per seed, about $2.30.
