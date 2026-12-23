import ast
import json
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("occupied", [False, True])
@pytest.mark.parametrize(
    "filename,version",
    [
        ("train_qwen_qlora.ipynb", "1.8"),
        ("train_qwen_qlora_v110.ipynb", "1.10"),
        ("train_qwen_qlora_v111.ipynb", "1.11"),
        ("train_qwen_qlora_v112.ipynb", "1.12"),
    ],
)
def test_notebook_refuses_to_overwrite_a_training_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    occupied: bool,
    filename: str,
    version: str,
) -> None:
    notebook = Path(__file__).parents[1] / "notebooks" / filename
    setup = "".join(
        json.loads(notebook.read_text(encoding="utf-8"))["cells"][1]["source"]
    )
    (tmp_path / "README.md").touch()
    python = tmp_path / ".venv/Scripts/python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr("sys.executable", str(python))
    output = tmp_path / f"outputs/qwen3-4b-arabic-qlora-v{version}"
    output.mkdir(parents=True)
    if occupied:
        (output / "run.json").write_text("saved run", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    if occupied:
        with pytest.raises(RuntimeError):
            exec(setup, {})
        assert (output / "run.json").read_text(encoding="utf-8") == "saved run"
    else:
        exec(setup, {})
        assert not list(output.iterdir())


@pytest.mark.parametrize(
    "filename",
    [
        "train_qwen_qlora.ipynb",
        "train_qwen_qlora_v110.ipynb",
        "train_qwen_qlora_v111.ipynb",
        "train_qwen_qlora_v112.ipynb",
    ],
)
def test_followup_training_requires_explicit_authorization(filename: str) -> None:
    notebook = Path(__file__).parents[1] / "notebooks" / filename
    training = next(
        "".join(c["source"])
        for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        if "trainer.train(" in "".join(c["source"])
    )
    with pytest.raises(RuntimeError, match="explicitly authorized"):
        exec(training, {"TRAINING_AUTHORIZED": False})


@pytest.mark.parametrize("version", ["v110", "v111", "v112"])
def test_model_loading_requires_training_authorization(version: str) -> None:
    name = f"notebooks/train_qwen_qlora_{version}.ipynb"
    notebook = Path(__file__).parents[1] / name
    loading = next(
        "".join(c["source"])
        for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        if "model = AutoModelForCausalLM.from_pretrained(" in "".join(c["source"])
    )
    with pytest.raises(RuntimeError, match="explicitly authorized"):
        exec(loading, {"TRAINING_AUTHORIZED": False})


def test_v110_dataset_preserves_decimal_targets_and_source() -> None:
    datasets = pytest.importorskip("datasets")
    notebook = Path(__file__).parents[1] / "notebooks/train_qwen_qlora_v110.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next(
        "".join(c["source"])
        for c in cells
        if "def to_trl_example(" in "".join(c["source"])
    )
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "to_trl_example"
    )
    namespace = {"json": json}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "notebook", "exec"),
        namespace,
    )
    row = {
        "available_tools": [],
        "messages": [
            {"role": "user", "content": "خصم 14.25%"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "print", "arguments": {"ratio": 0.1425}},
                    }
                ],
            },
        ],
    }
    frozen = json.dumps(row)
    converted = namespace["to_trl_example"](row)
    stored = datasets.Dataset.from_list([converted], on_mixed_types="use_json")[0]
    arguments = stored["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(arguments, str)
    assert json.loads(arguments) == {"ratio": 0.1425}
    assert json.dumps(row) == frozen


def _cells(version: str) -> list[str]:
    notebook = Path(__file__).parents[1] / f"notebooks/train_qwen_qlora_{version}.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    assert not any(c.get("outputs") for c in cells)
    return ["".join(c["source"]) for c in cells]


@pytest.mark.parametrize(
    "value,allowed", [(None, False), ("v1.11", False), ("v1.12", True)]
)
def test_v112_unlocks_only_for_its_own_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    allowed: bool,
) -> None:
    (tmp_path / "README.md").touch()
    monkeypatch.setattr("sys.executable", str(tmp_path / ".venv/Scripts/python.exe"))
    monkeypatch.setattr("sys.path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SILA_TRAINING_AUTHORIZED", raising=False)
    if value:
        monkeypatch.setenv("SILA_TRAINING_AUTHORIZED", value)
    namespace: dict = {}
    exec(_cells("v112")[1], namespace)
    assert namespace["TRAINING_AUTHORIZED"] is allowed


def test_v112_changes_the_data_but_not_the_recipe() -> None:
    old, new = _cells("v111"), _cells("v112")
    assert len(old) == len(new)
    # Loading, masking checks, quantization, LoRA, training settings, and the run.
    assert old[5:12] == new[5:12]
    assert not any("1.11" in source for source in new[1:5])


def test_v112_stops_without_a_frozen_target(tmp_path: Path) -> None:
    source = _cells("v112")[4]
    check = source[source.index("require(\n    GATE_PATH.is_file()") :]

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="Missing acceptance target"):
        exec(check, {"GATE_PATH": tmp_path / "gate.json", "require": require})
