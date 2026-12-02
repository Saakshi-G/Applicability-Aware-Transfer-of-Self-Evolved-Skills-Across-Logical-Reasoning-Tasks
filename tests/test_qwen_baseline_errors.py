"""Offline tests for Qwen(Ollama) solver / Gemini-judge dev pilot.

No downloads, GPU, Ollama server, or real Gemini key required.
"""

import json
import sys
import types
from pathlib import Path
from urllib import error

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import compare_baseline_errors as old
from experiments import compare_qwen_baseline_errors as new


class FakeResponse:
    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.obj).encode("utf-8")


def test_model_tag_returns_digest(monkeypatch):
    monkeypatch.setattr(new, "_json_request", lambda *args, **kwargs: {
        "models": [{"name": "qwen2.5:3b-instruct", "digest": "sha256:abc"}]
    })
    assert new.available_model_digest() == "sha256:abc"


def test_model_tag_missing_has_pull_instruction(monkeypatch):
    monkeypatch.setattr(new, "_json_request", lambda *args, **kwargs: {"models": []})
    with pytest.raises(RuntimeError, match="ollama pull qwen2.5:3b-instruct"):
        new.available_model_digest()


def test_model_tag_accepts_model_field(monkeypatch):
    monkeypatch.setattr(new, "_json_request", lambda *args, **kwargs: {
        "models": [{"model": "qwen2.5:3b-instruct"}]
    })
    assert new.available_model_digest() == "digest-unavailable"


def test_generate_api_sends_correct_prompt_and_deterministic_options(monkeypatch):
    calls = []

    def fake(url, **kwargs):
        calls.append((url, kwargs))
        return {"response": "Thinking ...\nFINAL ANSWER: (C)"}

    monkeypatch.setattr(new, "_json_request", fake)
    solver = new.make_ollama_solver(
        endpoint="http://127.0.0.1:11434/", model="qwen2.5:3b-instruct",
        max_new_tokens=1536, seed=0, timeout=77,
    )
    assert old.extract_answer(solver("my question")) == "(C)"
    url, kwargs = calls[0]
    assert url == "http://127.0.0.1:11434/api/generate"
    assert kwargs["payload"] == {
        "model": "qwen2.5:3b-instruct", "prompt": "my question", "stream": False,
        "options": {"temperature": 0, "seed": 0, "num_predict": 1536},
    }
    assert kwargs["timeout"] == 77
    assert "ollama" in solver.description


def test_generate_missing_response_is_error(monkeypatch):
    monkeypatch.setattr(new, "_json_request", lambda *args, **kwargs: {"done": True})
    with pytest.raises(RuntimeError, match="text 'response'"):
        new.make_ollama_solver()("Hello")


@pytest.mark.parametrize("value", [None, 12, []])
def test_generate_nonstring_response_is_error(monkeypatch, value):
    monkeypatch.setattr(new, "_json_request", lambda *args, **kwargs: {"response": value})
    with pytest.raises(RuntimeError):
        new.make_ollama_solver()("Hello")


def test_empty_text_is_a_parse_failure_not_a_transport_error(monkeypatch):
    monkeypatch.setattr(new, "_json_request", lambda *args, **kwargs: {"response": ""})
    assert old.extract_answer(new.make_ollama_solver()("Hello")) is None


def test_json_request_parses_json_response(monkeypatch):
    def fake_open(req, timeout=None):
        assert req.full_url.endswith("/api/generate")
        assert req.get_method() == "POST"
        assert json.loads(req.data)["model"] == "qwen2.5:3b-instruct"
        return FakeResponse({"response": "FINAL ANSWER: (A)"})

    monkeypatch.setattr(new.request, "urlopen", fake_open)
    assert new._json_request("http://127.0.0.1:11434/api/generate", payload={
        "model": "qwen2.5:3b-instruct"
    })["response"] == "FINAL ANSWER: (A)"


def test_json_request_connection_failure_is_actionable(monkeypatch):
    def fail(*args, **kwargs):
        raise error.URLError("connection refused")

    monkeypatch.setattr(new.request, "urlopen", fail)
    with pytest.raises(RuntimeError, match="Install/open Ollama"):
        new._json_request("http://127.0.0.1:11434/api/tags")


def test_json_request_ollama_error_is_actionable(monkeypatch):
    monkeypatch.setattr(new.request, "urlopen", lambda *a, **k: FakeResponse({
        "error": "model not found"
    }))
    with pytest.raises(RuntimeError, match="model not found"):
        new._json_request("http://127.0.0.1:11434/api/generate", payload={"prompt": "Hi"})


def test_solver_invalid_args():
    with pytest.raises(ValueError):
        new.make_ollama_solver(max_new_tokens=0)
    with pytest.raises(ValueError):
        new.make_ollama_solver(timeout=-1)


def test_real_examples_uses_only_dev_split(monkeypatch, tmp_path):
    import src.dataset
    import src.skill_library

    library = tmp_path / "skills.json"
    library.write_text(json.dumps([{
        "skill_id": "skill_006", "name": old.SKILL_NAME,
        "description": "Infer initial assignments from positional clues.",
        "applies_when": "fixed order", "does_not_apply_when": "swaps",
    }]))
    observed = []

    def fake_split(family, split):
        observed.append((family, split))
        return [
            {"id": "test:3", "config": "seven_objects", "input": "Q3", "target": "(A)"},
            {"id": "test:1", "config": "three_objects", "input": "Q1", "target": "(B)"},
        ]

    monkeypatch.setattr(src.dataset, "load_split", fake_split)
    examples, skill = new._real_examples_and_skill(library)
    assert observed == [("tracking_shuffled_objects", "dev")]
    assert [ex["id"] for ex in examples] == ["test:1", "test:3"]
    assert skill["name"] == old.SKILL_NAME


def test_run_pilot_has_separate_solver_and_judge_and_repair_detection(tmp_path):
    examples, skill, solver, judge = old._demo_data()
    qwen_calls, judge_calls = [], []

    def fake_qwen(prompt):
        qwen_calls.append(prompt)
        return solver(prompt)

    def fake_gemini(prompt):
        judge_calls.append(prompt)
        return judge(prompt)

    summary = new.run_pilot(
        examples=examples, skill=skill, solver=fake_qwen, judge=fake_gemini,
        mode="demo", output_dir=tmp_path, n_wrong=3, max_screen=8,
        model_identity="ollama-quantized-fake", judge_identity="gemini-fake",
    )
    assert len(qwen_calls) == 8  # five baseline screens + three forced prompts
    assert len(judge_calls) == 3  # judge only the selected baseline-wrong problems
    assert summary["forced_skill_repairs"] == 2
    assert summary["checker_rejected_but_forced_repaired"] == 1
    assert summary["applicability_judge"] == "gemini-fake"
    assert summary["solver"] == "ollama-quantized-fake"
    assert "SECRET GOLD" not in "\n".join(qwen_calls + judge_calls)


def test_run_pilot_reuses_completed_questions_and_model_identity(tmp_path):
    examples, skill, solver, judge = old._demo_data()
    first = new.run_pilot(
        examples=examples, skill=skill, solver=solver, judge=judge,
        mode="demo", output_dir=tmp_path, n_wrong=3, max_screen=8,
        model_identity="qwen-fake-v1", judge_identity="gemini-fake",
    )
    calls = []
    second = new.run_pilot(
        examples=examples, skill=skill,
        solver=lambda p: calls.append("qwen"),
        judge=lambda p: calls.append("judge"),
        mode="demo", output_dir=tmp_path, n_wrong=3, max_screen=8,
        model_identity="qwen-fake-v1", judge_identity="gemini-fake",
    )
    assert not calls
    assert second == first
    with pytest.raises(ValueError, match="different model"):
        new.run_pilot(
            examples=examples, skill=skill, solver=solver, judge=judge,
            mode="demo", output_dir=tmp_path, n_wrong=3, max_screen=8,
            model_identity="qwen-fake-v2", judge_identity="gemini-fake",
        )


def test_run_pilot_finds_zero_baseline_wrong(tmp_path):
    examples, skill, solver, judge = old._demo_data()
    summary = new.run_pilot(
        examples=examples, skill=skill,
        solver=lambda prompt: "FINAL ANSWER: (A)",
        judge=lambda prompt: (_ for _ in ()).throw(AssertionError("Shouldn't judge")),
        mode="demo", output_dir=tmp_path, n_wrong=3, max_screen=5,
        model_identity="qwen-fake", judge_identity="gemini-fake",
    )
    assert summary["baseline_errors_found"] == 0
    assert summary["forced_skill_repairs"] == 0


def test_run_pilot_does_not_use_test_split_or_gold_in_prompts(tmp_path):
    examples, skill, solver, judge = old._demo_data()
    for example in examples:
        example["target"] = "SECRET GOLD (Z)"
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return solver(prompt)

    new.run_pilot(
        examples=examples, skill=skill, solver=fake_llm,
        judge=lambda prompt: (prompts.append(prompt) or judge(prompt)),
        mode="demo", output_dir=tmp_path, n_wrong=2, max_screen=4,
        model_identity="qwen-fake", judge_identity="gemini-fake",
    )
    assert all("SECRET GOLD" not in prompt for prompt in prompts)


def test_cli_demo_with_temp_output(tmp_path):
    rc = new.main(["--demo", "--output-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "demo" / "summary.json").is_file()


@pytest.mark.parametrize("args", [
    ["--live", "--max-screen", "51"],
    ["--live", "--n-wrong", "0"],
    ["--live", "--n-wrong", "4", "--max-screen", "3"],
    ["--live", "--timeout", "0"],
    ["--live", "--ollama-url", "https://remote.example.net"],
])
def test_cli_rejects_invalid_configs(args):
    with pytest.raises(SystemExit) as exc:
        new.main(args)
    assert exc.value.code == 2


def test_cli_live_picks_qwen_solver_and_separate_gemini_judge(monkeypatch, tmp_path):
    examples, skill, solver, judge = old._demo_data()
    monkeypatch.setattr(new, "available_model_digest", lambda **kwargs: "sha:quant")
    monkeypatch.setattr(new, "_real_examples_and_skill", lambda library: (examples, skill))
    got = []

    def create_solver(**kwargs):
        def local_solver(prompt):
            got.append("qwen")
            return solver(prompt)
        local_solver.description = "ollama:qwen-fake:temp=0"
        return local_solver

    monkeypatch.setattr(new, "make_ollama_solver", create_solver)
    fake_src_llm = types.ModuleType("src.llm")
    fake_src_llm.DEFAULT_MODEL = "fake-gemini"

    def factory(model_name):
        assert model_name == "fake-gemini"
        def gemini(prompt):
            got.append("gemini")
            return judge(prompt)
        return gemini

    fake_src_llm.get_llm = factory
    monkeypatch.setitem(sys.modules, "src.llm", fake_src_llm)
    assert new.main([
        "--live", "--library", "anything.json", "--max-screen", "8",
        "--output-dir", str(tmp_path),
    ]) == 0
    assert got.count("qwen") == 8
    assert got.count("gemini") == 3
    assert "qwen" in json.loads((tmp_path / "live" / "summary.json").read_text())["solver"]


def test_cli_smoke_test_only_calls_qwen_no_gemini(monkeypatch, capsys):
    examples, skill, solver, judge = old._demo_data()
    monkeypatch.setattr(new, "available_model_digest", lambda **kwargs: "sha:quant")
    monkeypatch.setattr(new, "_real_examples_and_skill", lambda library: (examples, skill))
    tracked = []

    def get_solver(**kwargs):
        def f(prompt):
            tracked.append(prompt)
            return solver(prompt)
        f.description = "ollama:qwen-fake"
        return f

    monkeypatch.setattr(new, "make_ollama_solver", get_solver)
    assert new.main(["--smoke-test"]) == 0
    assert len(tracked) == 1
    assert "Parsed answer:" in capsys.readouterr().out
