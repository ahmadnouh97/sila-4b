"""Fixed, inference-only strength sweep of the saved v1.10 checkpoint 330."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Iterator

from sila.evaluate_models import (
    MODEL_ID,
    MODEL_REVISION,
    ensure_run_record,
    generate_predictions,
    read_predictions,
    sha256,
    write_json,
)
from sila.evaluation import score_examples
from sila.followup_data import to_example


@contextmanager
def strength_context(model: object, strength: float) -> Iterator[None]:
    """Apply the requested multiplier and verify every LoRA layer's scale."""
    from peft.helpers import rescale_adapter_scale
    from peft.tuners.lora.layer import LoraLayer

    if not 0 < strength <= 1:
        raise ValueError("strength must be in (0, 1]")
    original = [
        (m, dict(m.scaling)) for m in model.modules() if isinstance(m, LoraLayer)
    ]
    if not original:
        raise ValueError("No LoRA layers found")
    try:
        with rescale_adapter_scale(model, strength):
            for layer, scales in original:
                if layer.scaling != {k: v * strength for k, v in scales.items()}:
                    raise RuntimeError("Adapter scale was not applied")
            yield
    finally:
        if any(layer.scaling != scales for layer, scales in original):
            raise RuntimeError("Adapter scale was not restored")


def qualifies(historical: dict, fresh: dict, base: dict, fresh_base: dict) -> bool:
    """Keep preset floors as well as matched-reference preservation checks."""
    metric = "exact_tool_calls_correct"
    negative = "negative_case_correct"
    if any(
        historical[f"{lang}_counts"][key] < minimum
        for lang, key, minimum in (
            ("ar", metric, 60),
            ("en", metric, 62),
            ("ar", negative, 54),
        )
    ):
        return False
    if historical["en_counts"][metric] < base["en_counts"][metric]:
        return False
    return all(
        fresh[f"{lang}_counts"][key] >= max(fresh_base[f"{lang}_counts"][key], floor)
        for lang, key, floor in (
            ("ar", metric, 44),
            ("en", metric, 38),
            ("ar", negative, 11),
            ("en", negative, 9),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/development-v1.10-strength")
    )
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        choices=(0.25, 0.5, 0.75),
        default=(0.25, 0.5, 0.75),
        help="Strengths to evaluate, in the requested order",
    )
    args = parser.parse_args()
    adapter = Path("outputs/qwen3-4b-arabic-qlora-v1.10/checkpoint-330").resolve()
    reference = Path("outputs/development-v1.10-batch4")
    data = {
        "regression": Path("data/followup-v1.8-dev2/development.jsonl"),
        "fresh": Path("data/followup-v1.10/development.jsonl"),
    }
    inputs, baselines = {}, {}
    for kind, path in data.items():
        folder = reference / f"base-{kind}"
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        settings = summary["settings"]
        if (
            settings["model_id"] != MODEL_ID
            or settings["model_revision"] != MODEL_REVISION
        ):
            raise ValueError("Reference model differs from pinned base")
        if record != {**settings, "adapter": None} or settings["data_sha256"] != sha256(
            path
        ):
            raise ValueError("Reference settings or frozen data changed")
        for key, filename in (
            ("runner_sha256", "development.py"),
            ("inference_sha256", "evaluate_models.py"),
            ("batch_runner_sha256", "batched_inference.py"),
        ):
            if settings[key] != sha256(Path(__file__).with_name(filename)):
                raise ValueError("Reference inference code changed")
        if settings["inference_batch_size"] != 4:
            raise ValueError("Reference must use batch size 4")
        if any(version(k) != v for k, v in settings["software"].items()):
            raise ValueError("Reference software changed")
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        inputs[kind] = tuple(to_example(r) for r in rows)
        baselines[kind] = summary
    weights_hash = sha256(adapter / "adapter_model.safetensors")
    config_hash = sha256(adapter / "adapter_config.json")

    import peft.helpers
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        raise RuntimeError("CUDA with at least 4 GiB free is required")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hardware = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": str(torch.bfloat16),
        "cuda": torch.version.cuda,
        "chat_template_sha256": hashlib.sha256(
            tokenizer.chat_template.encode()
        ).hexdigest(),
    }
    for kind in data:
        if hardware != json.loads(
            (reference / f"base-{kind}" / "hardware.json").read_text()
        ):
            raise ValueError("Reference hardware/template differs")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(
        model, adapter, is_trainable=False, local_files_only=True
    )
    model.eval()
    summaries = {}
    try:
        for strength in args.strengths:
            summaries[strength] = {}
            for kind, examples in inputs.items():
                folder = (
                    args.output_dir / f"{kind}-strength-{round(strength * 100):03d}"
                )
                folder.mkdir(parents=True, exist_ok=True)
                settings = baselines[kind]["settings"]
                record = {
                    **settings,
                    "adapter": str(adapter),
                    "adapter_strength": strength,
                    "adapter_sha256": weights_hash,
                    "adapter_config_sha256": config_hash,
                    "strength_runner_sha256": sha256(Path(__file__)),
                    "peft_helpers_sha256": sha256(Path(peft.helpers.__file__)),
                }
                raw_path = folder / "responses.raw.jsonl"
                if raw_path.exists() and not (folder / "run.json").exists():
                    raise ValueError("Raw responses exist without a run record")
                ensure_run_record(folder / "run.json", record)
                ensure_run_record(folder / "hardware.json", hardware)
                generation = settings["generation"]
                predictions = read_predictions(
                    raw_path, examples, "adapter", generation
                )
                print(f"Starting strength {strength:g} {kind}", flush=True)
                with strength_context(model, strength):
                    predictions = generate_predictions(
                        model,
                        tokenizer,
                        examples,
                        raw_path,
                        "adapter",
                        generation,
                        predictions,
                        batch_size=4,
                    )
                summary = {
                    "settings": settings,
                    "adapter": str(adapter),
                    "adapter_strength": strength,
                }
                for language in ("ar", "en"):
                    indices = [
                        i for i, e in enumerate(examples) if e.language == language
                    ]
                    report = score_examples(
                        [examples[i] for i in indices],
                        [predictions[i] for i in indices],
                        output_format="qwen",
                    )
                    write_json(folder / f"{language}.scores.json", asdict(report))
                    summary[language] = report.rates
                    summary[f"{language}_counts"] = report.counts
                write_json(folder / "summary.json", summary)
                summaries[strength][kind] = summary
                print(f"Completed strength {strength:g} {kind}", flush=True)
    finally:
        del model
        torch.cuda.empty_cache()
    if weights_hash != sha256(
        adapter / "adapter_model.safetensors"
    ) or config_hash != sha256(adapter / "adapter_config.json"):
        raise RuntimeError("Saved checkpoint changed")
    eligible = [
        s
        for s, reports in summaries.items()
        if qualifies(
            reports["regression"],
            reports["fresh"],
            baselines["regression"],
            baselines["fresh"],
        )
    ]
    selected = (
        max(
            eligible,
            key=lambda s: summaries[s]["regression"]["ar_counts"][
                "exact_tool_calls_correct"
            ],
        )
        if eligible
        else None
    )
    result = {
        "eligible_strengths": eligible,
        "selected_strength": selected,
        "selected_adapter": str(adapter) if selected is not None else None,
        "promote_to_final_evaluation": False,
        "requires_response_quality_review": selected is not None,
        "adapter_sha256": weights_hash,
        "adapter_config_sha256": config_hash,
    }
    write_json(args.output_dir / "selection.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
