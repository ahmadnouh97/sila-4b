import json
from types import SimpleNamespace

import pytest

from sila.batched_inference import generate_batched_predictions, trim_generated
from sila.schemas import EvaluationExample, ToolDefinition


def test_eos_trimming_keeps_stop_and_never_trims_a_token_limit_response() -> None:
    assert trim_generated([7, 9, 0, 0], 9) == [7, 9]
    assert trim_generated([7, 8, 8, 8], 9) == [7, 8, 8, 8]
    assert trim_generated([9, 9], 9) == [9]


def test_batch_records_unpadded_lengths_stops_and_resumes_in_order(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024**2)

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        padding_side = "right"
        pad_token_id = 0
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, prompts, **kwargs):
            assert self.padding_side == "left"
            assert prompts == ["short", "longer"]
            return Inputs(
                input_ids=torch.tensor([[0, 1], [1, 2]]),
                attention_mask=torch.tensor([[0, 1], [1, 1]]),
            )

        def decode(self, ids, **kwargs):
            return str(ids)

    class Model:
        device = "cpu"
        config = SimpleNamespace(max_position_embeddings=20)

        def generate(self, **kwargs):
            assert kwargs["max_new_tokens"] == 4
            assert kwargs["do_sample"] is False
            return torch.tensor([[0, 1, 7, 9, 0, 0], [1, 2, 8, 8, 8, 8]])

    tools = (ToolDefinition("t", "tool", {"type": "object", "properties": {}}),)
    examples = tuple(
        EvaluationExample(str(i), "test", "en", "test", text, tools, False, None, None)
        for i, text in enumerate(("short", "longer"))
    )
    path = tmp_path / "raw.jsonl"
    tokenizer = Tokenizer()
    generation = {"max_new_tokens": 4, "do_sample": False}
    predictions = generate_batched_predictions(
        Model(), tokenizer, examples, path, "adapter", generation, [], 2
    )
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert [r["input_tokens"] for r in rows] == [1, 2]
    assert [r["output_tokens"] for r in rows] == [2, 4]
    assert [r["hit_token_limit"] for r in rows] == [False, True]
    assert tokenizer.padding_side == "right"
    before = path.read_bytes()
    assert (
        generate_batched_predictions(
            Model(), tokenizer, examples, path, "adapter", generation, predictions, 2
        )
        == predictions
    )
    assert path.read_bytes() == before
    first_line = before.splitlines(keepends=True)[0]
    path.write_bytes(first_line)
    resumed = generate_batched_predictions(
        Model(), tokenizer, examples, path, "adapter", generation, predictions[:1], 2
    )
    assert [r.generated_text for r in resumed] == [
        r.generated_text for r in predictions
    ]
    assert path.read_bytes().startswith(first_line)
    assert len(path.read_text().splitlines()) == 2
