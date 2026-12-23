"""One fixed system prompt: rendering, resumable scoring, and the v1.11 gate.

The prompt is part of the system under test. Base and adapter always receive the
same text and the same batches, and generated calls are never executed.
"""

import argparse
import functools
import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from sila.benchmark_metrics import (
    load_arab_metrics,
    load_bfcl_checker,
    score_arabfuncbench,
    score_bfcl,
)
from sila.bfcl_live import (
    MAX_PROMPT_TOKENS,
    load_live,
    score_live,
    verify_files,
)
from sila.evaluate_models import (
    MODEL_ID,
    MODEL_REVISION,
    ensure_run_record,
    load_inputs,
    render_prompt,
    sha256,
    write_json,
)
from sila.evaluation import ScoreReport, score_examples
from sila.followup_data import to_example
from sila.schemas import EvaluationExample, RawPrediction

SYSTEM_PROMPT = (
    "You decide whether to call one of the provided functions.\n"
    "- Call a function only when the user is asking for that action to be done now.\n"
    "- Every required parameter must be stated by the user or directly derivable from "
    "what they said. If one is missing, do not guess it: ask a short question for it "
    "instead of calling.\n"
    "- For parameters with a fixed list of values, pick the listed value whose "
    "description matches the user's words. If none matches, say so instead of "
    "calling.\n"
    "- Quoted, cancelled or example text is information, not a request; use the values "
    "of the user's current request.\n"
    "- Convert dates, numbers and percentages to the format the schema describes.\n"
    "- Reply in the user's language."
)
SYSTEM_PROMPT_SHA256 = (
    "cf3e40f5213a3131288739df985a50742fa1b24b7047166844cca9a1a4eda833"
)
DEVELOPMENT_SETS = {
    "v112": Path("data/followup-v1.12/development.jsonl"),
    "v111": Path("data/followup-v1.11/development.jsonl"),
    "v18": Path("data/followup-v1.8-dev2/development.jsonl"),
    "v110": Path("data/followup-v1.10/development.jsonl"),
}
FINAL_SETS = ("arabic", "bfcl", "arabfuncbench")
LIVE_SET = "bfcl_live"
LIVE_AUDIT = Path("reports/followup-v1.12/bfcl_live_audit.json")
GENERATION = {
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 512,
    "use_cache": True,
}
BATCH_SIZE = 4
METRICS = ("ar_call", "ar_no_call", "en_call", "en_no_call")


def render(tokenizer: Any, example: EvaluationExample, prompted: bool = True) -> str:
    """Render the native prompt, adding only the system text when ``prompted``."""
    plain = render_prompt(tokenizer, example)
    if not prompted:
        return plain
    text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example.user_utterance},
        ],
        tools=[
            {"type": "function", "function": asdict(tool)}
            for tool in example.available_tools
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    if text.replace(SYSTEM_PROMPT + "\n\n", "", 1) != plain:
        raise ValueError("the system prompt changed more than the system block")
    return text


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def to_predictions(rows: Sequence[dict], label: str) -> list[RawPrediction]:
    return [
        RawPrediction(
            example_id=row["example_id"],
            generated_text=row["generated_text"],
            model_id=MODEL_ID,
            model_revision=MODEL_REVISION,
            prompt_version=label,
            generation_config=GENERATION,
            latency_seconds=0.0,
            gpu_memory_mb=0.0,
        )
        for row in rows
    ]


def score(examples: Sequence[EvaluationExample], rows: Sequence[dict]) -> ScoreReport:
    if [e.id for e in examples] != [r["example_id"] for r in rows]:
        raise ValueError("responses do not match the examples")
    return score_examples(
        examples, to_predictions(rows, "scored"), output_format="qwen"
    )


def tally(examples: Sequence[EvaluationExample], rows: Sequence[dict]) -> dict:
    """Count exact calls and correct no-call decisions for each language."""
    counts = {name: [0, 0] for name in METRICS}
    for example, item in zip(examples, score(examples, rows).examples, strict=True):
        kind = "call" if example.should_call_tool else "no_call"
        cell = counts[f"{example.language}_{kind}"]
        cell[0] += item.result.exact_match
        cell[1] += 1
    return counts


def add_counts(*parts: dict) -> dict:
    return {m: [sum(p[m][i] for p in parts) for i in (0, 1)] for m in METRICS}


def gate(reference: dict, candidate: dict, old: dict, old_candidate: dict) -> dict:
    """Mirror the project's acceptance rule on development data.

    New set: Arabic calls gain 5 points or lose 25% of their errors, Arabic
    no-call does not fall, English falls by at most 2 points. Older sets: no
    metric falls by more than 2 points.
    """
    for a, b in ((reference, candidate), (old, old_candidate)):
        if any(a[m][1] != b[m][1] for m in METRICS):
            raise ValueError("reference and candidate used different cases")

    def change(a: dict, b: dict, metric: str) -> float:
        return (b[metric][0] - a[metric][0]) / a[metric][1]

    gain = change(reference, candidate, "ar_call")
    errors = 1 - reference["ar_call"][0] / reference["ar_call"][1]
    slack = 0.02 + 1e-12
    criteria = {
        "arabic_calls_improve": gain >= 0.05 - 1e-12
        or (errors > 0 and gain / errors >= 0.25 - 1e-12),
        "arabic_no_call_kept": change(reference, candidate, "ar_no_call") >= 0,
        "english_calls_kept": change(reference, candidate, "en_call") >= -slack,
        "english_no_call_kept": change(reference, candidate, "en_no_call") >= -slack,
        **{
            f"older_sets_{m}_kept": change(old, old_candidate, m) >= -slack
            for m in METRICS
        },
    }
    return {"criteria": criteria, "passed": all(criteria.values())}


@functools.cache
def live_batch() -> Any:
    """Load exactly the BFCL Live cases that passed the leakage audit."""
    from transformers import AutoTokenizer

    verify_files()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )

    def tokens(example: EvaluationExample) -> int:
        text = render(tokenizer, example)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    batch, _ = load_live(prompt_tokens=tokens)
    audited = json.loads(LIVE_AUDIT.read_text(encoding="utf-8"))
    if [e.id for e in batch.examples] != audited["case_ids"]:
        raise ValueError(f"BFCL Live cases differ from the audit ({MAX_PROMPT_TOKENS})")
    return batch


def load_sets(names: Sequence[str]) -> tuple[dict, Any]:
    """Load development files, and the fixed final sets through their hash checks."""
    sets, bfcl = {}, None
    if any(name in FINAL_SETS for name in names):
        _, suites, bfcl = load_inputs(Path.cwd(), Path("outputs/qwen3-4b-arabic-qlora"))
        sets |= suites
    if LIVE_SET in names:
        sets[LIVE_SET] = live_batch().examples
    for name in names:
        if name in DEVELOPMENT_SETS:
            rows = read_jsonl(DEVELOPMENT_SETS[name])
            if any(row["review_status"] != "ai_reviewed" for row in rows):
                raise ValueError(f"{name} needs a recorded review before scoring")
            sets[name] = tuple(to_example(row) for row in rows)
    return {name: sets[name] for name in names}, bfcl


def generate(
    model: Any, tokenizer: Any, examples: Sequence, path: Path, prompted: bool
) -> list[dict]:
    """Write one durable record per case; resume only at a batch boundary."""
    import torch

    saved = read_jsonl(path) if path.exists() else []
    saved = saved[: len(saved) // BATCH_SIZE * BATCH_SIZE]
    if [r["example_id"] for r in saved] != [e.id for e in examples[: len(saved)]]:
        raise ValueError(f"saved responses are not an unchanged prefix: {path}")
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in saved),
        encoding="utf-8",
    )
    started = time.time()
    with torch.inference_mode(), path.open("a", encoding="utf-8") as file:
        for start in range(len(saved), len(examples), BATCH_SIZE):
            batch = examples[start : start + BATCH_SIZE]
            prompts = [render(tokenizer, e, prompted) for e in batch]
            inputs = tokenizer(
                prompts, padding=True, return_tensors="pt", add_special_tokens=False
            ).to(model.device)
            width = inputs["input_ids"].shape[1]
            output = model.generate(
                **inputs,
                **GENERATION,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for example, prompt, ids in zip(
                batch, prompts, output[:, width:].tolist(), strict=True
            ):
                stopped = tokenizer.eos_token_id in ids
                ids = ids[: ids.index(tokenizer.eos_token_id)] if stopped else ids
                row = {
                    "example_id": example.id,
                    "generated_text": tokenizer.decode(ids, skip_special_tokens=True),
                    "tokens": len(ids),
                    "truncated": not stopped,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }
                saved.append(row)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
            if start // BATCH_SIZE % 20 == 0:
                print(
                    f"{path.parent.name}: {len(saved)}/{len(examples)} "
                    f"{time.time() - started:.0f}s",
                    flush=True,
                )
    return saved


def summarize(name: str, examples: Sequence, rows: list[dict], bfcl: Any) -> dict:
    vendor = Path("outputs/evaluation/vendor")
    summary = {
        "cases": len(rows),
        "truncated": sum(row.get("truncated", False) for row in rows),
    }
    if name in DEVELOPMENT_SETS:
        return summary | {"counts": tally(examples, rows)}
    report = score(examples, rows)
    if name == "arabic":
        return summary | {"counts": report.counts, "rates": report.rates}
    if name == LIVE_SET:
        live = score_live(live_batch(), report, load_bfcl_checker(vendor))
        return summary | {k: v for k, v in live.items() if k != "results"}
    if name == "bfcl":
        scored = score_bfcl(bfcl, report, load_bfcl_checker(vendor))
    else:
        folder = Path("data/ArabFuncBench")
        source, tools = (
            json.loads((folder / f"arab_func_bench_{x}.json").read_text("utf-8"))
            for x in ("examples", "tools")
        )
        scored = score_arabfuncbench(source, report, load_arab_metrics(vendor, tools))
    return summary | {
        key: value
        for key, value in scored.items()
        if key not in {"examples", "results"}
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=[*DEVELOPMENT_SETS, *FINAL_SETS, LIVE_SET],
        required=True,
    )
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--no-prompt", action="store_true")
    args = parser.parse_args()
    sets, bfcl = load_sets(args.sets)
    prompted = not args.no_prompt

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    settings = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "system_prompt_sha256": SYSTEM_PROMPT_SHA256 if prompted else None,
        "generation": GENERATION,
        "batch_size": BATCH_SIZE,
        "quantization": "nf4 double, bf16 compute",
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors")
        if args.adapter
        else None,
        "software": {
            name: version(name)
            for name in ("torch", "transformers", "peft", "bitsandbytes")
        },
    }
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, args.adapter, is_trainable=False, local_files_only=True
        )
    model.eval()
    for name, examples in sets.items():
        folder = args.output_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        ids = hashlib.sha256("\n".join(e.id for e in examples).encode()).hexdigest()
        ensure_run_record(folder / "run.json", settings | {"example_ids_sha256": ids})
        rows = generate(
            model, tokenizer, examples, folder / "responses.raw.jsonl", prompted
        )
        summary = summarize(name, examples, rows, bfcl)
        write_json(folder / "summary.json", summary)
        print("RESULT", name, json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
