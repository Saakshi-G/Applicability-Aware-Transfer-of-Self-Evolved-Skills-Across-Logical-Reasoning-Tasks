"""Offline tests for the forced-skill comparison (no Gemini or BBH download)."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import compare_borderline_skill as study


def test_demo_paired_results_and_no_duplicate_solver_calls():
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return study.demo_solver(prompt)

    rows = study.run_comparison(study.make_demo_cases(), fake)
    assert len(rows) == 3
    assert len(calls) == 6  # no extra call for applicability-selected
    assert [r["skill_effect"] for r in rows] == ["broken", "repaired", "unchanged_correct"]
    assert all(r["selected_prediction"] == r["no_skills_prediction"] for r in rows)
    assert all(r["selected_reused_no_skills"] for r in rows)


def test_demo_summary_has_correct_conditional_rates():
    rows = study.run_comparison(study.make_demo_cases(), study.demo_solver)
    summary = study.summarize(rows, expected_count=3, mode="demo")
    assert summary["correct_counts"] == {
        "no_skills": 2, "forced_skill": 2, "applicability_selected": 2
    }
    assert summary["forced_vs_no_skills"]["repaired"] == 1
    assert summary["forced_vs_no_skills"]["broken"] == 1
    assert summary["forced_vs_no_skills"]["positive_transfer_rate_given_baseline_wrong"] == 1
    assert summary["forced_vs_no_skills"]["negative_transfer_rate_given_baseline_correct"] == 0.5
    assert summary["partial_run"] is False


def test_no_gold_answer_text_in_solver_prompt():
    seen = []
    cases = study.make_demo_cases()
    for case in cases:
        case["example"]["target"] = "SECRET_GOLD_ANSWER_NOT_TO_SEND"

    def fake(prompt):
        seen.append(prompt)
        return "FINAL ANSWER: (A)"

    study.run_comparison(cases, fake)
    assert len(seen) == 6
    assert all("SECRET_GOLD_ANSWER_NOT_TO_SEND" not in p for p in seen)


def test_applicability_keep_reuses_forced_response():
    cases = study.make_demo_cases()[:1]
    cases[0]["verdict"]["kept"] = True
    rows = study.run_comparison(cases, study.demo_solver)
    assert rows[0]["selected_prediction"] == rows[0]["forced_skill_prediction"]
    assert rows[0]["selected_correct"] == rows[0]["forced_skill_correct"]
    assert rows[0]["selected_reused_no_skills"] is False


def test_unparseable_answer_is_recorded_not_guessed():
    cases = study.make_demo_cases()[:1]
    answers = iter(["Option (B) might be correct", "FINAL ANSWER: (A)"])
    rows = study.run_comparison(cases, lambda prompt: next(answers))
    assert rows[0]["no_skills_prediction"] == "UNPARSEABLE"
    assert rows[0]["solver_parse_failure_no_skills"] is True
    assert rows[0]["solver_parse_failure_forced"] is False
    assert rows[0]["no_skills_correct"] is False


def test_missing_verdict_fails_before_any_model_calls():
    case = study.make_demo_cases()[0]
    with pytest.raises(ValueError, match="Missing previous applicability verdict"):
        study.prepare_cases([case["example"]], case["skill"], {})


def test_mismatched_skill_id_or_name_fails():
    case = study.make_demo_cases()[0]
    verdict = dict(case["verdict"])
    verdict["skill_id"] = "skill_999"
    with pytest.raises(ValueError, match="Skill mismatch"):
        study.prepare_cases([case["example"]], case["skill"], {case["example"]["id"]: verdict})


def write_csv(path, rows):
    fields = ["question_id", "control_type", "skill_id", "skill_name",
              "model_applicable", "reason", "task", "split"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def example_csv_row(**updates):
    row = {"question_id": "tracking_shuffled_objects_three_objects:6",
           "control_type": "borderline_transfer_unlabeled",
           "skill_id": "skill_006", "skill_name": "Assign Initial Positions",
           "model_applicable": "False", "reason": "Different task requirements",
           "task": "tracking_shuffled_objects", "split": "dev"}
    row.update(updates)
    return row


def test_reads_cached_real_verdict_and_ignores_other_control_rows(tmp_path):
    file = tmp_path / "decisions.csv"
    write_csv(file, [example_csv_row(), example_csv_row(control_type="target_negative")])
    decisions = study.read_borderline_decisions(file)
    assert len(decisions) == 1
    assert decisions["tracking_shuffled_objects_three_objects:6"]["kept"] is False


def test_rejects_duplicate_decisions(tmp_path):
    file = tmp_path / "decisions.csv"
    write_csv(file, [example_csv_row(), example_csv_row()])
    with pytest.raises(ValueError, match="Duplicate"):
        study.read_borderline_decisions(file)


@pytest.mark.parametrize("reason", [
    "Could not parse applicability decision.",
    "Invalid applicability value.",
    "Empty LLM response.",
])
def test_rejects_parser_failures_as_invalid_cached_judgments(tmp_path, reason):
    file = tmp_path / "decisions.csv"
    write_csv(file, [example_csv_row(reason=reason)])
    with pytest.raises(ValueError, match="parse/empty"):
        study.read_borderline_decisions(file)


def test_rejects_non_dev_cached_verdict(tmp_path):
    file = tmp_path / "decisions.csv"
    write_csv(file, [example_csv_row(split="test")])
    with pytest.raises(ValueError, match="Not a Tracking Shuffled Objects dev"):
        study.read_borderline_decisions(file)


def test_write_csv_and_json(tmp_path):
    rows = study.run_comparison(study.make_demo_cases(), study.demo_solver)
    report = study.summarize(rows, expected_count=3, mode="demo")
    csv_path, json_path = study.save_results(rows, report, tmp_path / "pilot")
    with csv_path.open(newline="", encoding="utf-8") as f:
        loaded = list(csv.DictReader(f))
    assert len(loaded) == 3
    assert json.loads(json_path.read_text())["correct_counts"]["forced_skill"] == 2


def test_live_loads_only_dev_examples(monkeypatch, tmp_path):
    from src import dataset
    from src.skill_library import SkillLibrary
    called = []
    library = tmp_path / "library.json"
    SkillLibrary([{"skill_id": "skill_006", "name": "Assign Initial Positions",
                   "description": "Use initial ordering clues."}]).save(library)
    examples = [{"id": f"q:{i}", "config": c, "input": f"Q{i}", "target": "(A)"}
                for i, c in enumerate(("three_objects", "five_objects", "seven_objects"))]

    def fake_load(family, split):
        called.append((family, split))
        return examples

    monkeypatch.setattr(dataset, "load_split", fake_load)
    csv_path = tmp_path / "decisions.csv"
    write_csv(csv_path, [example_csv_row(question_id=e["id"]) for e in examples])
    cases = study.load_live_cases(library, csv_path, 3)
    assert called == [("tracking_shuffled_objects", "dev")]
    assert [c["example"]["id"] for c in cases] == ["q:0", "q:1", "q:2"]
