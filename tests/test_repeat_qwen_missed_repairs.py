"""Offline tests for the two-case Qwen repeatability experiment."""
import csv
import json
from pathlib import Path

import pytest

from experiments import repeat_qwen_missed_repairs as repeat


def _pilot_csv(path, *, rows=None):
    names = ("question_id", "gold_answer", "skill_id", "skill_name", "baseline_prediction",
             "baseline_correct", "forced_prediction", "forced_correct", "checker_decision",
             "checker_reason", "checker_parse_failure", "missed_repair", "forced_parse_failure")
    rows = rows if rows is not None else [
        {"question_id": repeat.REPAIRED_IDS[0], "gold_answer": "(A)"},
        {"question_id": repeat.REPAIRED_IDS[1], "gold_answer": "(E)"},
    ]
    for item in rows:
        item.setdefault("skill_id", "skill_006")
        item.setdefault("skill_name", repeat.earlier.SKILL_NAME)
        item.setdefault("baseline_prediction", "(B)")
        item.setdefault("baseline_correct", "False")
        item.setdefault("forced_prediction", item["gold_answer"])
        item.setdefault("forced_correct", "True")
        item.setdefault("checker_decision", "REJECT")
        item.setdefault("checker_reason", "Static ordering vs dynamic swaps")
        item.setdefault("checker_parse_failure", "False")
        item.setdefault("missed_repair", "True")
        item.setdefault("forced_parse_failure", "False")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _real_cases(tmp_path):
    cases, skill = repeat.demo_data()
    cases[0]["example"]["id"] = repeat.REPAIRED_IDS[0]
    cases[1]["example"]["id"] = repeat.REPAIRED_IDS[1]
    cases[1]["example"]["target"] = "(E)"
    examples = [c["example"] for c in cases]
    prior = repeat.read_original_repairs(_pilot_csv(tmp_path / "old.csv"))
    for case in cases:
        case["prior"]["skill_id"] = skill["skill_id"]
    out = repeat.prepare_cases(examples, skill, prior)
    return out, skill


def test_parse_seeds():
    assert repeat.parse_seeds("0,1, 3") == (0, 1, 3)


@pytest.mark.parametrize("raw", ["", "0,", ",1", "0,,2", "-1", "0,0", "x", "1.2"])
def test_bad_seeds(raw):
    with pytest.raises(ValueError):
        repeat.parse_seeds(raw)


def test_parse_boolean():
    assert repeat.parse_bool("TRUE", "x") is True
    assert repeat.parse_bool(False, "x") is False
    with pytest.raises(ValueError):
        repeat.parse_bool("maybe", "x")


def test_valid_original_repairs(tmp_path):
    rows = repeat.read_original_repairs(_pilot_csv(tmp_path / "old.csv"))
    assert set(rows) == set(repeat.REPAIRED_IDS)
    assert all(rows[x]["checker_decision"] == "REJECT" for x in rows)


@pytest.mark.parametrize("key,value", [
    ("missed_repair", "False"), ("baseline_correct", "True"),
    ("forced_correct", "False"), ("checker_decision", "KEEP"),
    ("checker_parse_failure", "True"), ("forced_parse_failure", "True"),
    ("skill_name", "Wrong skill"),
])
def test_reject_invalid_original_repairs(tmp_path, key, value):
    rows = [{"question_id": repeat.REPAIRED_IDS[0], "gold_answer": "(A)", key: value},
            {"question_id": repeat.REPAIRED_IDS[1], "gold_answer": "(E)"}]
    with pytest.raises(ValueError):
        repeat.read_original_repairs(_pilot_csv(tmp_path / "old.csv", rows=rows))


def test_missing_original_repair(tmp_path):
    with pytest.raises(ValueError, match="Missing requested"):
        repeat.read_original_repairs(_pilot_csv(tmp_path / "old.csv", rows=[
            {"question_id": repeat.REPAIRED_IDS[0], "gold_answer": "(A)"}
        ]))


def test_duplicate_pilot_repair(tmp_path):
    with pytest.raises(ValueError, match="Repeated question"):
        repeat.read_original_repairs(_pilot_csv(tmp_path / "old.csv", rows=[
            {"question_id": repeat.REPAIRED_IDS[0], "gold_answer": "(A)"},
            {"question_id": repeat.REPAIRED_IDS[0], "gold_answer": "(A)"},
            {"question_id": repeat.REPAIRED_IDS[1], "gold_answer": "(E)"},
        ]))


def test_prepare_cases_validates_dev_split(tmp_path):
    cases, skill = _real_cases(tmp_path)
    with pytest.raises(ValueError, match="isn't in"):
        repeat.prepare_cases([cases[0]["example"]], skill, {c["example"]["id"]: c["prior"] for c in cases})


def test_prepare_cases_checks_gold(tmp_path):
    cases, skill = _real_cases(tmp_path)
    bad = [dict(c["example"]) for c in cases]
    bad[0]["target"] = "(C)"
    with pytest.raises(ValueError, match="Gold answer mismatch"):
        repeat.prepare_cases(bad, skill, {c["example"]["id"]: c["prior"] for c in cases})


def test_prepare_cases_checks_skill_identity(tmp_path):
    cases, skill = _real_cases(tmp_path)
    prior = {c["example"]["id"]: dict(c["prior"]) for c in cases}
    prior[cases[0]["example"]["id"]]["skill_id"] = "different"
    with pytest.raises(ValueError, match="Skill ID mismatch"):
        repeat.prepare_cases([c["example"] for c in cases], skill, prior)


@pytest.mark.parametrize("plain,forced,gold,effect", [
    ("(B)", "(A)", "(A)", "repaired"),
    ("(A)", "(B)", "(A)", "broken"),
    ("(A)", "(A)", "(A)", "unchanged_correct"),
    ("(B)", "(B)", "(A)", "unchanged_wrong"),
    (None, "(A)", "(A)", "unparseable"),
    ("(A)", None, "(A)", "unparseable"),
])
def test_effect_of(plain, forced, gold, effect):
    assert repeat.effect_of(plain, forced, gold) == effect


def test_repeat_trials_saves_raw_and_summary(tmp_path):
    cases, skill = _real_cases(tmp_path)
    calls = []

    def factory(seed):
        def solve(prompt):
            assert "SECRET_GOLD" not in prompt
            calls.append((seed, prompt))
            forced = "Learned reasoning skills:" in prompt
            if "DEMO_A:" in prompt:
                return "Think... FINAL ANSWER: (A)" if forced else "Think... FINAL ANSWER: (B)"
            return "FINAL ANSWER: (E)" if forced else "FINAL ANSWER: (D)"
        return solve

    out = tmp_path / "results"
    result = repeat.run_trials(cases, skill, seeds=(0, 1), temperature=0,
                               solver_factory=factory, output=out,
                               model_identity="fake", mode="demo")
    assert len(calls) == 8  # 2 cases x 2 seeds x 2 solver conditions
    assert result["original_repairs_reproduced"] == 4
    assert result["completed_paired_trials"] == 4
    assert result["valid_answer_pairs"] == 4
    assert (out / "trials.csv").is_file()
    assert (out / "summary.json").is_file()
    responses = list((out / "responses").glob("*.txt"))
    assert len(responses) == 8
    rows = repeat.earlier._read_csv(out / "trials.csv", repeat.CSV_FIELDS)
    assert len(rows) == 4
    assert all(r["checker_decision"] == "REJECT" and r["checker_reason"] for r in rows)
    assert all(r["reproduced_original_repair"] == "True" for r in rows)
    assert json.loads((out / "summary.json").read_text())["effect_counts"]["broken"] == 0
    # no new model requests on rerun / checkpoint resume
    repeat.run_trials(cases, skill, seeds=(0, 1), temperature=0,
                      solver_factory=factory, output=out,
                      model_identity="fake", mode="demo")
    assert len(calls) == 8


def test_config_change_refuses_existing_checkpoint(tmp_path):
    cases, skill = _real_cases(tmp_path)
    def factory(seed):
        return lambda prompt: "FINAL ANSWER: (A)"
    output = tmp_path / "check"
    repeat.run_trials(cases, skill, seeds=(0,), temperature=0,
                      solver_factory=factory, output=output,
                      model_identity="fake", mode="demo")
    with pytest.raises(ValueError, match="different settings"):
        repeat.run_trials(cases, skill, seeds=(0,), temperature=0.3,
                          solver_factory=factory, output=output,
                          model_identity="fake", mode="demo")


def test_partial_resume_after_one_case(tmp_path):
    cases, skill = _real_cases(tmp_path)
    calls = []

    def factory(seed):
        def solve(prompt):
            calls.append(prompt)
            if len(calls) == 3:
                raise RuntimeError("synthetic interruption")
            return "FINAL ANSWER: (A)"
        return solve

    output = tmp_path / "interrupt"
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        repeat.run_trials(cases, skill, seeds=(0,), temperature=0,
                          solver_factory=factory, output=output,
                          model_identity="fake", mode="demo")
    rows = repeat.earlier._read_csv(output / "trials.csv", repeat.CSV_FIELDS)
    assert len(rows) == 1
    resumed_calls = []
    def resumed_factory(seed):
        def solve(prompt):
            resumed_calls.append(prompt)
            return "FINAL ANSWER: (B)"
        return solve
    summary = repeat.run_trials(cases, skill, seeds=(0,), temperature=0,
                                solver_factory=resumed_factory, output=output,
                                model_identity="fake", mode="demo")
    assert summary["completed_paired_trials"] == 2
    assert len(resumed_calls) == 2


def test_unparseable_not_counted_as_repaired(tmp_path):
    cases, skill = _real_cases(tmp_path)
    def factory(seed):
        def solve(prompt):
            return "FINAL ANSWER: (A)" if "Learned reasoning skills:" in prompt else "No answer"
        return solve
    s = repeat.run_trials(cases, skill, seeds=(0,), temperature=0,
                          solver_factory=factory, output=tmp_path / "invalid",
                          model_identity="fake", mode="demo")
    assert s["original_repairs_reproduced"] == 0
    assert s["valid_answer_pairs"] == 0
    assert s["effect_counts"]["unparseable"] == 2


def test_model_temperature_payload(monkeypatch):
    seen = {}
    def fake_request(url, *, payload, timeout):
        seen.update(payload)
        return {"response": "FINAL ANSWER: (A)"}
    monkeypatch.setattr(repeat.qwen, "_json_request", fake_request)
    solver = repeat.make_solver(model="qwen2.5:3b-instruct", endpoint="http://127.0.0.1:11434",
                                temperature=0.3, max_new_tokens=100, timeout=30, seed=17)
    assert solver("question") == "FINAL ANSWER: (A)"
    assert seen["options"] == {"temperature": 0.3, "seed": 17, "num_predict": 100}
    assert seen["prompt"] == "question"
    assert seen["stream"] is False


def test_model_exact_original_default(monkeypatch):
    received = {}
    def fake_factory(**kwargs):
        received.update(kwargs)
        return lambda prompt: "OK"
    monkeypatch.setattr(repeat.qwen, "make_ollama_solver", fake_factory)
    llm = repeat.make_solver(model="qwen2.5:3b-instruct", endpoint="http://127.0.0.1:11434",
                             temperature=0.0, max_new_tokens=1536, timeout=300, seed=0)
    assert llm("a") == "OK"
    assert received["seed"] == 0
    assert received["max_new_tokens"] == 1536


def test_demo_cli(tmp_path, capsys):
    assert repeat.main(["--demo", "--seeds", "0,1", "--output-dir", str(tmp_path / "out")]) == 0
    assert "OFFLINE DEMO" in capsys.readouterr().out


def test_demo_refuses_invalid_options(tmp_path):
    with pytest.raises(SystemExit) as exc:
        repeat.main(["--demo", "--temperature", "-0.4", "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 2
