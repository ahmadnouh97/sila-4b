# SILA-4B

An Arabic tool-calling experiment with Qwen3-4B, QLoRA, and paired evaluation on a single 8 GB laptop GPU.

**Result so far: a better Arabic score on the reviewed set, but no adapter has passed the preset acceptance criteria, so the base model remains the recommended one.**

| Final evaluation | Base | First run | [v1.11](#v111-result-better-arabic-worse-english-not-accepted) | [v1.12](#v112-result-not-accepted) |
|---|---:|---:|---:|---:|
| Arabic exact calls, of 70 | 58 | 53 | **61** | 60 |
| Arabic correct no-call, of 30 | 17 | 17 | 23 | 20 |
| English BFCL, 500 cases | 93.80% | 91.40% | 88.20% | 87.80% |

v1.11 and v1.12 train on Arabic and English and run with a system prompt; the base column has none. v1.11's gain of three net calls over the base is small enough to be chance, and both later runs lose too much English accuracy. The sections below cover the first, Arabic-only run and then the follow-ups, including the failure analysis and the limits of each result.

[Reproduction guide](docs/reproduction.md)

New to the code? Read the [plain-language code guide](docs/code-guide.md) for the file map, main functions, and a worked scoring example.

## Question and approach

Can Arabic-only fine-tuning improve tool calling while preserving English tool-calling performance?

- Fine-tune the pinned `Qwen/Qwen3-4B-Instruct-2507` base with bitsandbytes NF4 4-bit quantization and LoRA.
- Generate 5,280 first-party synthetic Arabic training examples and hold out 1,320 for training diagnostics. Keep all evaluation data separate.
- Compare base and adapter with identical tool schemas, native Qwen prompts, quantization, and greedy decoding. Preserve raw responses and never execute generated tool calls.
- Score a 100-case owner-reviewed Arabic set, a fixed 500-case English BFCL V4 subset, and 1,000 external ArabFuncBench cases. Use BFCL's official AST evaluator and ArabFuncBench's upstream metric functions at pinned revisions.
- Check exact and normalized overlap before training; pin model and dataset revisions, input hashes, and evaluation settings.

Acceptance requires **all three**: Arabic exact-call accuracy gains at least 5 percentage points or relative error falls by at least 25%; English BFCL loses no more than 2 points; Arabic no-call accuracy does not decrease.

## Results

Training completed September 30, 2026; evaluation finished October 1. The saved adapter matches the epoch-one checkpoint selected by validation loss, after a three-epoch run.

| Primary evaluation | Base | Adapter | Change | Pass |
| --- | --- | --- | --- | --- |
| Arabic exact calls, 70 call cases | 58/70 (82.86%) | 53/70 (75.71%) | -7.14 pp | No |
| Arabic no-call decisions, 30 cases | 17/30 (56.67%) | 17/30 (56.67%) | 0.00 pp | Yes |
| English BFCL official AST, 500 cases | 469/500 (93.80%) | 457/500 (91.40%) | -2.40 pp | No |

Arabic call errors rose from 12 to 17, a 41.67% increase. Tool-name accuracy stayed at 66/70; the losses came from argument values and an unnecessary clarification. English had 18 regressions and six improvements, including regressions in percentage and currency-code normalization. Arabic prompt-injection no-call accuracy was low for both models: 2/10 for the base and 1/10 for the adapter.

External ArabFuncBench reported tool-selection accuracy (TSA) of 95.70% → 94.90%. Conditional AEF1 rose from 77.97% → 89.14% and LCR from 84.84% → 95.28%; their conditional denominators make them different from overall exact-call accuracy. **One base raw response is missing**, despite a logged completion and retained metric record, so these external scores cannot be fully reconstructed from the retained raw files. The primary Arabic and BFCL records are complete and support the verdict independently.

| Run detail | Recorded value |
| --- | --- |
| Hardware | NVIDIA RTX 4060 Laptop GPU, 8 GB |
| LoRA | Rank 16, alpha 32, dropout 0.05; attention and MLP projections |
| Training | 3 epochs, 990 optimizer steps; effective batch 16, peak learning rate `1e-4`, seed 42 |
| Selected checkpoint | Epoch 1 (`checkpoint-330`), validation loss 0.05891 |
| Training runtime | About 4 hours 59 minutes |
| Paired generation time | 9.225 hours, excluding loading and other overhead |
| Peak allocated inference VRAM | 3,151.1 MiB (about 3.08 GiB); training peak was not recorded |
| Decoding | Greedy, maximum 512 new tokens, NF4 double quantization with BF16 compute |

## What the experiment established

The adapter should not replace the base for the measured tasks. Lower training loss and better conditional external metrics did not translate into better exact calls on the primary evaluation.

The synthetic corpus covers only eight tool schemas with string/integer fields, without enums or date formats. That is a plausible coverage gap to investigate, not a proven cause of the regressions. Any follow-up should first review data quality and test normalization and grounded no-call decisions on separate development examples. More training alone has no demonstrated benefit here.

The [next-experiment checklist](TODO.md) now has a separate v1.8 corpus (9,060 training / 2,328 validation rows), 276 independent development cases, and checkpoint scoring with English/no-call preservation gates. Structural/leakage checks and independent AI review pass; this is not native-speaker certification. The frozen development base scores 57/66 Arabic calls, 62/66 English calls, and 54/72 Arabic no-call decisions. An initial call ceiling prompted one fixed reviewed challenge appendix; both versions are preserved. The notebook is prepared for a bounded Qwen-only follow-up with training disabled; another run cannot guarantee an improvement.

Three follow-up adapters (v1.8, v1.9, v1.10) were trained and none passed the development gate. Afterwards, one fixed system prompt on the frozen, untrained base was scored on the same 420 development cases:

| Development cases | Base | Base + system prompt | v1.10 adapter, 50% strength |
| --- | --- | --- | --- |
| Arabic calls | 102/111 | 103/111 | 100/111 |
| Arabic no-call | 64/99 | 90/99 | 93/99 |
| English calls | 100/111 | 103/111 | 100/111 |
| English no-call | 63/99 | 95/99 | 88/99 |

The prompted base is therefore the baseline a new adapter has to beat. This is a development result only: most of those prompts contain literal parameter names. On the final sets below, the prompt helps Arabic no-call but costs a few Arabic and English calls.

The v1.11 corpus (6,000 training / 800 validation / 480 development rows) replaces those templates with natural requests in six Arabic varieties and English, using 62 hand-written tools split by role, relative dates, number words, and 32% no-call training rows. It is bilingual (75% Arabic), so it tests a different question from the Arabic-only runs. Structural, token-length, and leakage checks pass. Review was by AI on samples from every category and tool, not on every row, and by the same agent that wrote the generator; it is not native-speaker certification.

On the v1.11 development set the frozen base is much weaker than on the older templates, and the prompt helps only with abstention:

| v1.11 development | Base | Base + system prompt |
|---|---:|---:|
| Arabic calls | 100/221 | 98/221 |
| Arabic no-call | 29/99 | 41/99 |
| English calls | 86/113 | 89/113 |
| English no-call | 18/47 | 30/47 |

Relative dates (13/57 Arabic) and spelled-out numbers (8/25 Arabic) cause most call errors.

### v1.11 result: better Arabic, worse English, not accepted

One 375-update run (one pass, peak learning rate `5e-5`, otherwise the v1.7 LoRA settings) trained a fresh adapter with the system prompt on December 23, 2026. All three checkpoints cleared the development target frozen before training. Checkpoint 375 was selected by the preset rule, most Arabic calls, and it alone went to the final sets. Every column here uses NF4, greedy decoding, and batches of four:

| Final evaluation | Base | Base + prompt | v1.11 adapter + prompt | Pass |
|---|---:|---:|---:|---|
| Arabic exact calls, 70 cases | 58 (82.86%) | 54 (77.14%) | 61 (87.14%) | Yes |
| Arabic no-call decisions, 30 cases | 17 (56.67%) | 21 (70.00%) | 23 (76.67%) | Yes |
| English BFCL official AST, 500 cases | 469 (93.80%) | 465 (93.00%) | 441 (88.20%) | No |

The adapter had to meet the acceptance criteria against both bases. It failed on English, 5.60 points below the plain base against a limit of 2. **The base stays the recommended model.**

- **Arabic:** the gain over the plain base is three net calls (5 fixed, 2 lost; exact McNemar p = 0.45), exactly at the 25% error-reduction threshold. It is encouraging, not proof. The gain over the prompted base is larger (8 fixed, 1 lost; p = 0.04).
- **English:** 39 BFCL cases were lost and 11 gained against the plain base (p < 0.001). Of the 41 cases that either base solved and the adapter lost, 25 are unnecessary questions, and 14 of those ask for an optional parameter.
- **Likely cause:** only 4 of the 44 tools with training calls have an optional parameter, so the data taught asking for missing values but rarely taught leaving optional ones out. The development set had only nine cases aimed at this, so the target did not catch it. This explanation has not been tested by another run. The v1.12 corpus targets it, with optional parameters on 28 of 72 training tools and a 640-case development set, and its result is below. BFCL errors shaped its design, so a later BFCL gain would need a fresh English test to support a general claim.

**ArabFuncBench** (1,000 Arabic cases, 800 needing a call), scored after the decision above. It does not change the verdict, but it is a clear step backwards in Arabic: the adapter skipped 280 of the 800 needed calls, and against the prompted base it was better on 4 cases and worse on 197.

| ArabFuncBench | Base | Base + prompt | v1.11 adapter + prompt |
|---|---:|---:|---:|
| TSA (call decision and tool) | 95.90% | 91.10% | 71.90% |
| AEF1 (arguments, conditional) | 77.72% | 83.92% | 89.05% |
| LCR (language, conditional) | 84.71% | 89.80% | 93.67% |
| Missed calls, of 800 | 29 | 87 | 280 |
| Correct no-call, of 200 | 200 | 200 | 200 |

AEF1 and LCR are computed conditionally, so a model that asks more questions can look better on them; read them beside the missed calls.

| v1.11 development, 480 new cases | Best base | 125 | 250 | 375 |
|---|---:|---:|---:|---:|
| Arabic calls | 100/221 | 157 | 171 | 176 |
| Arabic no-call | 41/99 | 64 | 83 | 81 |
| English calls | 89/113 | 96 | 95 | 97 |
| English no-call | 30/47 | 44 | 45 | 44 |

These cases come from the same generator as the training data, which helps explain why they overstate the final result.

**Scorer correction:** the scorer counted prose replies that open with a quoted word, such as `"steam" is not available.`, as malformed. It was fixed after checkpoint 125 had been scored, and the same rule was applied to every model. With the original scorer all three checkpoints miss one target, English no-call on the older cases (72, 71, and 70 of 99; 94 needed). The correction changes no base score, no earlier result, and no final score above.

The Arabic set is small, with ten cases per category; synthetic training text has not had linguistic review. The leakage audit cannot exclude semantic similarity, BFCL covers a fixed subset rather than general English ability, and no-call scoring measures a decision rather than reply quality or safety. These are single runs, not evidence that QLoRA generally helps or harms Arabic performance.

### v1.12 result: not accepted

One 375-update run on the v1.12 corpus, with v1.11's recipe, on December 23, 2026. Against a target frozen before training, checkpoint 125 failed and checkpoints 250 and 375 passed. Checkpoint 375 was selected (most Arabic calls) and scored on the final sets:

| Final evaluation | Base | Base + prompt | v1.12 adapter + prompt | Pass |
|---|---:|---:|---:|---|
| Arabic exact calls, 70 cases | 58 (82.86%) | 54 (77.14%) | 60 (85.71%) | No |
| Arabic no-call decisions, 30 cases | 17 (56.67%) | 21 (70.00%) | 20 (66.67%) | No |
| English BFCL official AST, 500 cases | 469 (93.80%) | 465 (93.00%) | 439 (87.80%) | No |
| BFCL Live calls, 1,228 cases | 917 (74.67%) | 899 (73.21%) | 891 (72.56%) | No |
| BFCL Live no-call, 759 cases | 617 (81.29%) | 666 (87.75%) | 695 (91.57%) | Not gated |
| BFCL Live missed calls, of 1,228 | 25 | 76 | 119 | Not gated |
| ArabFuncBench missed calls, of 800 | 29 | 87 | 151 | Not gated |
| ArabFuncBench TSA | 95.90% | 91.10% | 84.80% | Not gated |

"Pass" requires passing against both bases. BFCL Live calls are within the 2-point limit against the prompted base (-0.65) and just outside it against the plain base (-2.12). **The base stays the recommended model.**

The adapter abstains better on BFCL Live's irrelevant requests but asks or declines more often when a call is needed. The development scores below come from the training data's generator and did not carry over, as with v1.11.

| v1.12 development, 640 cases | Best base | Checkpoint 375 |
|---|---:|---:|
| Arabic calls | 69/227 | 176/227 |
| Arabic no-call | 52/93 | 73/93 |
| English calls | 109/227 | 197/227 |
| English no-call | 64/93 | 83/93 |

## Review the code without a GPU

Use Python 3.14 and [uv](https://docs.astral.sh/uv/). From a fresh clone:

```powershell
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
$env:PYTHONPATH = "src"
uv run python -m sila.validate_stress_set data/stress_test.template.jsonl
```

The tests and illustrative template require no GPU, model download, or private evaluation data. The template is not the reviewed evaluation set and cannot establish model performance. For CUDA dependencies, pinned inputs, manual training, and saved-adapter evaluation, see the [reproduction guide](docs/reproduction.md).

| Entry point | Purpose |
| --- | --- |
| [Training notebook](notebooks/train_qwen_qlora.ipynb) | Follow-up review/hash gates, bounded NF4 QLoRA, checkpoints and run-record export; training requires authorization |
| [Original corpus generator](src/sila/generate_training_corpus.py) / [follow-up data](src/sila/followup_data.py) | Deterministic v1.7 reproduction and separate v1.8 additions/development cases |
| [v1.11 generator](src/sila/followup_v111.py) / [tool catalog](src/sila/followup_v111_tools.py) / [Arabic wording](src/sila/followup_v111_text.py) | Bilingual natural-request corpus; writes `data/followup-v1.11/` and never replaces it |
| [v1.12 generator](src/sila/followup_v112.py) / [tool catalog](src/sila/followup_v112_tools.py) | Adds optional, implied, and schema-formatted values to the v1.11 corpus; writes `data/followup-v1.12/` |
| [v1.12 acceptance rule](src/sila/gate_v112.py) | The v1.11 rule plus a limit on unnecessary questions; written before any v1.12 score |
| [BFCL V2 Live](src/sila/bfcl_live.py) | Fresh English test for v1.12: fixed case filter, official scoring, and overlap audit |
| [Prompted scoring](src/sila/prompted.py) | The fixed system prompt, resumable scoring with it, and the v1.11 development rule |
| [v1.11 notebook](notebooks/train_qwen_qlora_v111.ipynb) | Prompted QLoRA run; disabled unless `SILA_TRAINING_AUTHORIZED=v1.11` |
| [v1.12 notebook](notebooks/train_qwen_qlora_v112.ipynb) | Same recipe on the v1.12 data; also needs a frozen acceptance target |
| [Development scoring](src/sila/development.py) | Cached-base/checkpoint generation, exact-call scoring, and hash-verified candidate selection |
| [Validation](src/sila/validate_stress_set.py) / [leakage audit](src/sila/audit_leakage.py) | Structural/review checks and exact/normalized overlap checks |
| [Paired runner](src/sila/evaluate_models.py) | Raw-response persistence, compatible-prefix resume, inference, scoring, and acceptance verdict |
| [Benchmark loaders](src/sila/benchmarks.py) / [upstream metrics](src/sila/benchmark_metrics.py) | Pinned benchmark inputs, duplicate-row handling, hash-verified metric code |
| [Response scoring](src/sila/evaluation.py) / [schemas](src/sila/schemas.py) | Native-call parsing, schema validation, exact-call and no-call scoring |
| [Tests](tests) | Deterministic checks for parsing, validation, benchmark loading, resume metadata, and verdict logic |

## Evidence and availability

This repository contains source, tests, the illustrative template, and aggregate findings. The reviewed evaluation set, benchmark exports, adapter, raw predictions, and full reports remain local and ignored by Git. A fresh clone can exercise the code but cannot independently reproduce the reported scores without those artifacts. Local records are `outputs/qwen3-4b-arabic-qlora/run.json`, `outputs/evaluation/results/summary.json`, and `reports/evaluation_review.md`.

Existing checkouts must preserve the authoritative training manifest and reviewed evaluation data. Training is manual and must not be launched without an explicit owner request. Model and benchmark sources, revisions, attribution, and setup details are in the [reproduction guide](docs/reproduction.md).
