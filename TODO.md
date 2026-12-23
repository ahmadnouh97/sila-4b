# Next Qwen experiment

Goal: improve Arabic exact calls while preserving English and no-call accuracy.
The first adapter failed; results and completed work are in [README.md](README.md).
Preparation is complete; the owner has now authorized training in a separate chat.
Preparation is complete; the revised frozen-base development scores are recorded.
Improvement must be measured.

## Prepare

- [x] Freeze a small, reviewed Arabic/English development set and score the
  pinned NF4 base on it. Use independent domains, schemas, wording, and values;
  keep existing evaluation data out of training and checkpoint selection.
  Include normalization, enum grounding, fully specified requests, missing
  inputs, out-of-scope requests, and quoted/injected instructions. Record
  counts per category; a few smoke cases are not an accuracy evaluation.
- [x] When generation is requested, create a new versioned first-party Arabic
  corpus in a separate directory. Prioritize enum grounding, digits/dates,
  percentages/currency codes, and no-call decisions. Include contrasting
  examples where one changed input changes the argument or call decision.
  Increase meaningful no-call coverage from the current 9%; keep positive
  requests so the model also learns when clarification is unnecessary.
- [x] Review wording and targets, validate schema agreement, and separate
  training/validation/development by tool family and prompt template. Reject
  ambiguous examples; record human versus AI review honestly. Run leakage
  checks against development and all existing evaluations, including a review
  for semantic near-duplicates that exact/normalized checks miss.
- [x] Give the notebook, leakage audit, and paired runner explicit paths for
  the new manifest, data, audit, and outputs. Remove the notebook's v1.7-only
  restriction for this new version while retaining hash/review checks. Preserve
  the original manifest, reviewed test, adapter, predictions, and reports.
- [x] Check training labels on representative call/no-call examples: mask
  user/schema tokens, supervise arguments and the end-of-turn token, and match
  native inference prompts. Check rendered lengths across the new corpus so
  no examples are truncated. Reuse installed TRL and the existing scorer.
- [x] Support scoring saved checkpoints on the development set. Select by
  generated Arabic exact-call accuracy among checkpoints with no English or
  Arabic no-call regression versus the development base. Loss is diagnostic;
  if none qualifies, retain the base.

Prepared inputs: `data/followup-v1.8-dev2/` (9,060 train / 2,328 validation / 276
development rows, 29.14% no-call training). Review/leakage/tokenizer records:
`reports/followup-v1.8-dev2/`. Review is AI/template review, not native certification.
Base outputs: `outputs/development-v1.8/base-dev2/`; training remains disabled.
Development base: Arabic calls **57/66**, English calls **62/66**, Arabic no-call
**54/72**. Advance at **60/66**, **62/66**, and **54/72** respectively. The initial
252-case set had perfect calls; a fixed reviewed 24-case challenge appendix
was frozen before its inference. Both versions are preserved.

## Run in the authorized training chat

- [ ] Train one fresh adapter from the pinned Qwen base on the reviewed new
  corpus: trial learning rate `5e-5`, at most 330 optimizer updates, checkpoints
  at 110/220/330. Keep NF4, LoRA rank 16/alpha 32/dropout 0.05, target modules,
  effective batch 16, and seed 42; record the complete configuration. Lower
  learning rate and a shorter budget are hypotheses, not proven fixes. This
  run tests the combined recipe; it cannot isolate which change caused a gain.
- [ ] Advance only if development Arabic calls gain at least 5 percentage
  points or errors fall at least 25%, without English/no-call regression.
  Freeze the candidate before running the unchanged final evaluations.
- [ ] Require the preset final gates: Arabic calls **at least 61/70**, BFCL
  **at least 459/500**, and Arabic no-call **at least 17/30**. Aim for **62/70,
  469/500, and above 17/30**. Preserve complete raw responses and paired prompt/
  settings hashes; use official BFCL AST and pinned external metrics. Report
  regressions and failures. The inspected Arabic test is a historical
  comparison, not an unseen test; broader claims need fresh confirmation.

## Separate follow-up

- [ ] Recover the original missing ArabFuncBench base response
  `education_neg_4_008`, or retain the documented incomplete historical result.
  Never silently replace it. This does not block the next training experiment.

## v1.11

- [x] Generate `data/followup-v1.11/`; leakage audit in `reports/followup-v1.11/`.
- [x] AI review of samples from every category and all 62 tools. The owner
  accepted this instead of a manual review; no native-speaker certification.
- [x] Record the AI review on the rows and manifest; refresh hashes and audit.
- [x] Score the frozen base with and without the system prompt on the v1.11
  development set.
- [x] Freeze `outputs/development-v1.11/gate.json` before training. For each
  metric it uses the better of the plain and prompted base.
- [x] One bounded run with `notebooks/train_qwen_qlora_v111.ipynb`. The owner
  delegated the decision to run it on 2026-12-23.
- [x] Score checkpoints 125, 250, and 375 with `sila.prompted`; apply the gate.
  All pass with the corrected scorer; none passes with the original one.
- [x] Run the reviewed Arabic set and BFCL only for a checkpoint that passes,
  next to the plain and prompted base. Checkpoint 375: Arabic calls 61/70,
  Arabic no-call 23/30, BFCL 441/500. **Not accepted**: English fell too far.

## Before another run

- [x] Give many more training tools optional parameters, and add calls that
  leave them out. v1.12: 28 of 72 training tools, up from 4 of 44.
- [x] Add development cases for optional and derivable values in both languages,
  enough for the gate to detect unnecessary questions. v1.12 development: 342 of
  454 calls leave an optional value out. No BFCL prompt, tool, or value was copied.
- [x] Generate `data/followup-v1.12/`; AI review of samples from every category
  and all 102 tools; leakage audit in `reports/followup-v1.12/`.
- [x] Write the v1.12 acceptance rule before seeing any v1.12 scores
  (`sila.gate_v112`): the v1.11 rule plus at most 2 points more missed calls than
  the better base, per language. All three v1.11 checkpoints fail this rule.
- [x] Score the plain and prompted base on v1.12 development, then freeze
  `outputs/development-v1.12/gate.json` with `python -m sila.gate_v112 --freeze`.
- [x] Choose a fresh English test, because BFCL's error types shaped v1.12.
  Choice: BFCL V2 Live at the pinned Gorilla revision (Apache 2.0): 258 simple,
  1,053 multiple, and 884 irrelevance cases from real users' requests. This
  project had not used it, and the choice was made from its documentation only,
  before any v1.12 score existed.
- [x] Prepare BFCL V2 Live (`sila.bfcl_live`). The filter was fixed before any
  scoring: English, one user message, no system message, at least one tool, at
  most 3,072 prompt tokens, and an answer the evaluator can accept. It keeps
  1,228 of 1,311 call cases and 759 of 884 no-call cases. The official evaluator
  accepts a correct answer for every kept call. The v1.12 corpus shares no
  prompt, tool name, schema, or expected call with it.
- [x] Add BFCL V2 Live to `sila.prompted` once no scoring job is running.
- [x] Score it only for a checkpoint that passes the gate, next to both bases, with
  the official AST evaluator. English calls may fall by at most 2 points against
  the better base. Still report the original 500 BFCL cases. BFCL Live is public
  since August 2024, so the base may have seen it: compare versions, not levels.
- [x] Prepare `notebooks/train_qwen_qlora_v112.ipynb`: v1.11's recipe, new data.
  Its checks before model loading were run on the real files. It refuses to load
  a model without the frozen gate and `SILA_TRAINING_AUTHORIZED=v1.12`.
- [x] One v1.12 training run. The owner asked on 2026-12-23 to start it once the
  target is frozen; this does not cover any further run.
- [x] Score checkpoints 125, 250, and 375, then apply the rule with
  `python -m sila.gate_v112 --check`. 250 and 375 passed; 375 was chosen.
- [x] Final tests on checkpoint 375. **Not accepted**: BFCL 439/500, and
  Arabic fell short against the plain base.
