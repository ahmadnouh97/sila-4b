import pytest


def test_strength_gate_keeps_original_floors_and_fresh_preservation() -> None:
    from sila.adapter_strength import qualifies

    def scores(ar, en, arn, enn):
        return {
            "ar_counts": {"exact_tool_calls_correct": ar, "negative_case_correct": arn},
            "en_counts": {"exact_tool_calls_correct": en, "negative_case_correct": enn},
        }

    base = scores(57, 62, 53, 54)
    fresh_base = scores(45, 38, 11, 9)
    assert qualifies(scores(60, 62, 72, 72), scores(45, 38, 27, 27), base, fresh_base)
    assert not qualifies(scores(59, 62, 72, 72), fresh_base, base, fresh_base)
    assert not qualifies(scores(60, 61, 72, 72), fresh_base, base, fresh_base)
    assert not qualifies(scores(60, 62, 53, 72), fresh_base, base, fresh_base)
    assert not qualifies(
        scores(60, 62, 72, 72), scores(44, 38, 27, 27), base, fresh_base
    )


def test_temporary_strength_changes_delta_and_restores_on_error() -> None:
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from sila.adapter_strength import strength_context

    model = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    model[0].weight.data.zero_()
    model = peft.get_peft_model(
        model, peft.LoraConfig(r=1, lora_alpha=1, target_modules=["0"])
    )
    layer = model.base_model.model[0]
    layer.lora_A["default"].weight.data.fill_(1)
    layer.lora_B["default"].weight.data.fill_(2)
    model.eval()
    x = torch.ones(1, 2)
    assert model(x).item() == 4
    for strength, expected in ((0.25, 1), (0.5, 2), (0.75, 3)):
        with strength_context(model, strength):
            assert model(x).item() == expected
        assert model(x).item() == 4
    with pytest.raises(RuntimeError):
        with strength_context(model, 0.5):
            raise RuntimeError("interrupted")
    assert model(x).item() == 4
