"""Optional left-padded inference; preserve one durable raw record per case."""

import hashlib
import json
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sila.evaluate_models import MODEL_ID, MODEL_REVISION, PROMPT_VERSION, render_prompt
from sila.schemas import RawPrediction


def trim_generated(tokens: list[int], eos_token_id: int) -> list[int]:
    """Remove batch fill after the first EOS, retaining the actual stop token."""
    try:
        return tokens[: tokens.index(eos_token_id) + 1]
    except ValueError:
        return tokens


def generate_batched_predictions(
    model: Any,
    tokenizer: Any,
    examples: tuple,
    path: Path,
    variant: str,
    generation: dict,
    existing: list[RawPrediction],
    batch_size: int,
) -> list[RawPrediction]:
    """Generate contiguous batches without changing prompt text or decoding."""
    import torch

    if batch_size < 1:
        raise ValueError("batch size must be positive")
    predictions = list(existing)
    context = (
        model.disable_adapter()
        if variant == "base" and hasattr(model, "disable_adapter")
        else nullcontext()
    )
    previous_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        with context, torch.inference_mode(), path.open("a", encoding="utf-8") as file:
            # Recreate an interrupted batch with its original padding/composition.
            resume_start = len(existing) // batch_size * batch_size
            for start in range(resume_start, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                prompts = [render_prompt(tokenizer, e) for e in batch]
                inputs = tokenizer(
                    prompts, padding=True, return_tensors="pt", add_special_tokens=False
                ).to(model.device)
                width = inputs["input_ids"].shape[1]
                if (
                    width + generation["max_new_tokens"]
                    > model.config.max_position_embeddings
                ):
                    raise ValueError("batch context limit exceeded; no truncation")
                input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                started = time.perf_counter()
                output = model.generate(
                    **inputs,
                    **generation,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                generated_rows = output[:, width:].tolist()
                for offset, (example, prompt, ids) in enumerate(
                    zip(batch, prompts, generated_rows)
                ):
                    ids = trim_generated(ids, tokenizer.eos_token_id)
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    if start + offset < len(existing):
                        if text != existing[start + offset].generated_text:
                            raise ValueError(
                                "resumed batch differs from saved response"
                            )
                        continue
                    raw = RawPrediction(
                        example_id=example.id,
                        generated_text=text,
                        model_id=MODEL_ID
                        if variant == "base"
                        else MODEL_ID + "+arabic-qlora",
                        model_revision=MODEL_REVISION,
                        prompt_version=PROMPT_VERSION,
                        generation_config=generation,
                        latency_seconds=elapsed / len(batch),
                        gpu_memory_mb=torch.cuda.max_memory_allocated() / 1024**2,
                    )
                    row = {
                        **asdict(raw),
                        "prompt_sha256": hashlib.sha256(
                            prompt.encode("utf-8")
                        ).hexdigest(),
                        "input_tokens": input_lengths[offset],
                        "output_tokens": len(ids),
                        "hit_token_limit": len(ids) == generation["max_new_tokens"]
                        and ids[-1] != tokenizer.eos_token_id,
                        "batch_size": len(batch),
                        "batch_wall_seconds": elapsed,
                        "latency_semantics": "batch wall time divided by batch size",
                    }
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    file.flush()
                    os.fsync(file.fileno())
                    predictions.append(raw)
                print(
                    f"{path.stem}: {len(predictions)}/{len(examples)} "
                    f"(batch {len(batch)}, {elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        tokenizer.padding_side = previous_padding
    return predictions
