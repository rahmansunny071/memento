# Lessons from Memento and Memento v2

What building the two releases taught us about data generation, distillation, SFT and RL. The task: a 4B model that manages its own long-term memory through five tools, scored on recall, updates, forgetting, using memories unprompted ("proactive") and knowing when it was never told ("abstain").

## The short version

1. **Data that fixes the student's own failures mattered most.** Memento v2 came from 2,214 rows, most of them a stronger model's passing answers to questions Memento failed. It gained 7.1 points on a fresh test. A larger set of 4,621 rows, built mostly from Memento's own passing answers, gained 0.8, which is within noise.
2. **A filtered teacher can produce a student that beats it.** gpt-oss-120b scores 60.7 on the first test set. The student trained on its filtered answers, plus Mistral Large 3's, scores 71.4.
3. **SFT did most of the work, and RL added little.** RL gained 3.6 points on a weak SFT model, about 1 on a better one and 0.1 on the best one.
4. **Check the tools, the questions and the scoring before training.** A better search and prompt gave 7 points with no training. Later, 110 of 241 failures we read were caused by our own questions, labels or scoring.
5. **Set the pass mark before the run, and use a dev set.** Our cheapest good decisions were stopping early.

## How to read the evidence

| Label | Meaning |
| --- | --- |
| **Tested** | A comparison on the same questions and setup, with a 95% interval or several runs behind it |
| **Observed** | Measured, but several things changed at once or the sample is small |
| **Belief** | Our best explanation. We did not test it |

**Scores are only comparable inside one block below.** The first release's 72.4 used the old questions and scoring. The second release's 81.1 and 88.3 used new conversations, a new prompt and a judge that reads the whole reply (up to 250 words). Going from 72.4 to 88.3 is not a 16-point gain.

MemScore is the average pass rate of the five categories. Judged scores use 3 runs per model unless noted. Names such as "SFT v3" in the logs are explained in [docs/README.md](../README.md), and entries cited here are in [DECISIONS](../DECISIONS.md) and [WHAT_BROKE](../WHAT_BROKE.md).

## What happened

**First release** (300 test conversations, old scoring, search v2, prompt v2):

| Model | How it was made | MemScore |
| --- | --- | ---: |
| Base | Qwen3-4B-Instruct-2507 | 39.6 |
| Early SFT (SFT v2) | 2,332 rows from gpt-oss-120b | 60.1 |
| Early RL (RL-300) | 300 GRPO steps on the early SFT | 63.7 |
| Memento-SFT (SFT v3) | 12,860 rows from two teachers, plus general-skill rows | 71.4 |
| **Memento** (RL v2) | 75 GRPO steps on Memento-SFT | **72.4** |

**Second release** (new conversations, new scoring, search v2, prompt v3). The first three rows are dev scores and the last is the final test:

| Step from Memento | Set | Memento | New model | Gain (95% interval) |
| --- | --- | ---: | ---: | ---: |
| SFT on mostly its own answers (SFT v4) | dev, 120 conversations | 82.5 | 83.3 | +0.8 (-1.8 to +3.2) |
| SFT on DeepSeek-V4-Pro's answers (SFT v5) | dev, 360 | 79.9 | 86.5 | +6.6 (+4.7 to +8.3) |
| 25 GRPO steps on top of SFT v5 (RL v3) | dev, 360 | | 86.6, against SFT v5's 86.5 | +0.1 (-0.8 to +1.0) |
| **SFT v5, released as Memento v2** | test, 300 | 81.1 | **88.3** | **+7.1 (+5.2 to +9.0)** |

On the 120 dev conversations both second-round SFTs were scored on, SFT v5 beats SFT v4 by 4.8 points (2.0 to 7.6).

## Data generation

**Split the answers, not only the people.** *Tested.* Our first build shared no people or conversations between train and test, yet 95% of the test's question-and-answer pairs also appeared in train, because the inserted facts came from small lists. Always guessing train's most common answer scored about 12%. Separate, larger value lists brought that down to 0.4%. (WHAT_BROKE Environment 8)

**Check that a person could answer each question.** *Observed.* We read 241 failed recall and proactive questions from one run and traced 110 to our side:
- 43 looked right in the reply but were graded on its last line only. This is our reading; they were not judged again.
- 35 needed an ingredient that the dish's name didn't reveal.
- 26 turned on "next Friday", which can mean two different days.
- 6 had a wrong label or a rule that was too strict.

The first release's RL trained on questions of these kinds, so part of its $31.40 went to them. (WHAT_BROKE Evaluation 33)

**Audit the rows, not only the pass mark.** *Observed.* Keeping a whole conversation because it scored full marks let bad rows through three times: 158 that ended without a reply, 809 whose open answers nobody had judged, and advice rows that passed without searching memory. Check the ending, the tool calls, repeats, secrets, and whether the behaviour you want is there. (WHAT_BROKE Environment 9, 11, 12)

**Diagnose a low yield before generating more.** *Observed.* The teacher passed few proactive questions, and the plan was to write more of them. There were already 516; it was failing them. A hint fixed that for a $0.50 pilot. (WHAT_BROKE Environment 6)

**Retrying the same teacher runs dry.** *Observed.* On 665 hard conversations, successive gpt-oss-120b rounds gave 226 full passes from 665 tries, then 61 from 391, then 28 from 322. (DECISIONS 76)

## Distillation

We only trained on teachers' written answers and tool calls. We never tried distilling from a teacher's probabilities.

**Pick a teacher that passes what the student fails.** *Tested as a package.* This is the biggest difference between the two second-round SFTs:

| | SFT v4 | SFT v5 (Memento v2) |
| --- | --- | --- |
| Rows | 4,621 | 2,214 |
| Largest source | Memento itself, 2,261 | DeepSeek-V4-Pro, 1,540 |
| Rows from Memento | 49% | none |
| Gain on dev | +0.8 | +6.6 |

Only 8% of SFT v4's rows covered questions Memento never passed, and 42% were rows it had already been trained on. SFT v5 also changed the reply length, the notes and the mix of "never told" rows, so we can't say how much came from the teacher alone. (DECISIONS 124 to 126, WHAT_BROKE Evaluation 36 and 37)

**A teacher doesn't have to be better at everything.** *Observed.* On questions picked because Memento failed them, DeepSeek passed 77% of those about user facts, where Memento averaged 27%. In the same conversations it was worse at current values (80% against 91%) and old values (66% against 78%). So we used it for the gaps and kept older rows for the rest. (DECISIONS 125)

**Filtering is what lets the student pass the teacher.** *Observed.* Under the same search and prompt, gpt-oss-120b scores 60.7 on the first test set and Memento-SFT 71.4, a gap of 10.7 (8.6 to 12.6). The student saw only passing answers, with several tries on hard conversations, a hint and a second teacher. We didn't separate those effects.

**Give the teacher a hint the student never sees.** *Observed.* With a private hint to look for constraints and respect them, gpt-oss-120b's proactive pass rate rose from 5% to 60% in a 40-conversation pilot, and from 5% to 35% at full size. We removed the hint from the saved rows. (WHAT_BROKE Environment 6)

**Ask for the format you need.** *Observed.* Many correct DeepSeek answers were thrown away for length or format. Asking for short replies raised the usable ones from 64 of 143 to 192 of 219. (DECISIONS 125)

**Use the base model's own answers to protect general skills.** *Observed.* Training only on memory conversations cost 3.3 points on IFEval, an instruction-following test. With about 14% general rows answered by the base model itself, the drop was 1.3, inside our 2-point limit. Other parts of the data changed too. (WHAT_BROKE Evaluation 20 and 24)

## SFT

**It was the best value.** *Observed.* Memento-SFT's training run cost $4.30 and scored 11.4 points above the early SFT (9.3 to 13.5) on the same setup. That leaves out its teacher data, and data is the bigger cost: Memento v2's whole round cost $16.71, of which $12.05 was DeepSeek calls.

**More rows are not better by themselves.** *Observed.* Going from 2,332 to 12,860 rows helped the first release, when the new rows covered new ground. In the second, half as many well-chosen rows beat twice as many familiar ones. Before training, count how many rows the starting model already passes.

**It could teach what we thought only RL could.** *Tested, and our earlier view was wrong.* After the first release we wrote that the remaining weak spots needed a reward, not more imitation. SFT from a stronger teacher then raised recall from 67.3 to 83.5 and proactive from 78.0 to 90.6 on the final test.

**A better average can hide a loss.** *Tested.* Memento v2 got worse at giving the current value after a change (91.7 to 81.4), hypotheticals (82.5 to 75.7) and sensitive details (95.4 to 91.4). In 41 of its 63 current-value misses it had saved the right note but never saw it when answering. *Belief:* it saves more notes, so the right one gets crowded out. Showing more notes and matching their labels raised current values from 88.0 to 94.6 on dev, with no training. (WHAT_BROKE Evaluation 39, DECISIONS 129)

**"Never told" rows need a partner.** *Belief.* SFT v4 had 935 rows ending in "never told" and only 41 answering a fact from an old conversation, and the model began giving up on facts it had. In SFT v5 each such row came with a similar question that does have an answer.

## RL

| RL run | Started from | Steps | Gain (95% interval) | Cost |
| --- | --- | ---: | ---: | ---: |
| Early RL | early SFT, 60.1 | 300 | +3.6 (+1.9 to +5.3) | $41.87 for the last 100 steps alone, which added 0.5 |
| Memento | Memento-SFT, 71.4 | 75 | +1.0 (-0.3 to +2.2) | $31.40 |
| On Memento v2 (RL v3) | Memento v2, 86.5 | 25 | +0.1 (-0.8 to +1.0) | $9.84, with setup and scoring |

The starting scores in the last row are on the second release's dev set, so don't compare them with the rows above.

**RL moved habits, not knowledge.** *Observed.* In the early run, forget requests that leaked because the model never called the forget tool fell from 35.9% to 4.5%. Recall and updates barely moved. (The 35.9% and 4.5% come from a side analysis that isn't in the public logs.) Memento's RL left the tool calls almost where SFT had put them. (WHAT_BROKE Evaluation 13 and 30)

**Why it added so little.** *Belief.* We have three explanations and tested none of them:
- **Weak signal:** each step used one conversation with 8 attempts.
- **Little to learn from:** RL needs attempts that differ in score. On 55 of 300 test conversations Memento-SFT was already perfect in every run.
- **Small updates:** in the last run the model hardly moved from where it started.

This covers short GRPO runs with one conversation per step. It does not show that RL can't help this task.

**Don't trust a rising training reward.** *Observed.* During Memento's RL the training reward roughly doubled, from about 0.33 to 0.65, while the test score was the same at steps 25 and 50. Score saved checkpoints on held-out questions instead. (WHAT_BROKE Training 32)

**Write the cheats before the reward.** *Tested.* We played nine cheating strategies against the reward before any RL. Two got through. We then found a third: an empty memory that answered "you asked me to forget that" to every forget question. All three were closed before we spent GPU time. (WHAT_BROKE Environment 3)

**Limit the length of a conversation in tokens.** *Observed.* One runaway conversation of about 150,000 tokens crashed a training step and cost about $6. (WHAT_BROKE Training 26)

## Search, prompt and scoring

These aren't training, but they decided what training could show.

- **Fix the tools first.** *Tested.* A better search and prompt took the early SFT from 53 to 60.1 with no training, more than RL gave it. Update questions had been failing because the search missed notes that used other words, such as "location" for "city". (WHAT_BROKE Evaluation 15 and 23)
- **A smarter search can be worse.** *Tested.* Letting Memento rank its own notes cost 3.3 points (2.0 to 4.8). It dropped old and forgotten notes that some questions need. (DECISIONS 109)
- **Ask whether the note was found or just not used.** *Observed.* We blamed search for failed food questions. In all 119 we checked, the model had seen the right note. (WHAT_BROKE Evaluation 32)
- **Keep the test set for the end.** The first release's RL checkpoints were compared on its test set, so 72.4 may be slightly flattering. The second release tuned on dev and used its test once. (WHAT_BROKE Evaluation 34)
- **Test on data you didn't build.** *Observed.* The early SFT gained 22 points on our own test and about 10 on untouched ConvoMem conversations. The first Memento also beat the base model on LongMemEval, 38.0 to 22.0. Memento v2 has not been run on outside memory benchmarks. (WHAT_BROKE Training 25)

## What we would do next time

1. Score the base model, then read its failures. Fix the questions, search and scoring first.
2. Freeze a dev set with at least 60 questions per type, and a test set to use once.
3. Run the student several times on the training conversations and keep the questions it fails.
4. Pilot two or three teachers on those questions. Pick by question type, and use a hint if one helps.
5. Keep passing answers only, audit the rows, add about 10 to 15% general rows, and train a short SFT.
6. Compare with a pass mark set in advance, by question type as well as on average.
7. Try RL last, for about 25 steps, on habits that code can check. Stop if dev doesn't move.

## What we still don't know

- How much of Memento v2's gain came from the teacher, and how much from choosing failed questions, shorter replies or the new row mix.
- Whether RL would help with many conversations per step, or with a reward for the tool calls themselves.
- Whether full fine-tuning would beat LoRA. Every run here used LoRA.
- How the first Memento does with the new search. Only Memento v2 was scored with it.
- Whether Memento v2's gain holds on outside memory benchmarks and in real use.

## Where the numbers come from

Scores and costs come from the logs and the saved evaluation runs. Four intervals were worked out for this report by resampling the saved runs' conversations 2,000 times: early RL against early SFT, Memento-SFT against early SFT, Memento-SFT against gpt-oss-120b, and SFT v5 against SFT v4. The other intervals are from the logs. The steps to reproduce each release are in [recipes/](../../recipes/README.md).
