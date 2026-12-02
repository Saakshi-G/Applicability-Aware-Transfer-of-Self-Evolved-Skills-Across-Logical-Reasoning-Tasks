"""Offline tests for experiments/validate_applicability_controls.py.

    python -m pytest tests/test_applicability_controls.py -v
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.validate_applicability_controls import (
    balanced_examples, demo_judge, get_skill, load_live_cases, make_cases,
    make_synthetic_demo, run_cases, save, summarize, swap_control_skill,
)


def test_balances_three_five_seven():
    records = [
        {"config": c, "id": f"{c}:{i}"} for c in
        ("three_objects", "five_objects", "seven_objects") for i in range(4)
    ]
    assert [x["config"] for x in balanced_examples(records, 5)] == [
        "three_objects", "five_objects", "seven_objects", "three_objects", "five_objects"
    ]


def test_controls_contain_expected_four_groups_and_borderline():
    cases = make_synthetic_demo()
    assert [c["control_type"] for c in cases] == [
        "source_positive", "source_negative", "target_negative",
        "target_positive", "borderline_transfer_unlabeled",
    ]
    assert [c["expected"] for c in cases] == [True, False, False, True, None]
    assert {c["task"] for c in cases} == {"logical_deduction", "tracking_shuffled_objects"}
    assert {c["split"] for c in cases} == {"validation", "dev"}
    assert sum(c["skill_source"] == "synthetic_control" for c in cases) == 2


def test_synthetic_swap_skill_is_appropriately_named():
    skill = swap_control_skill()
    assert skill["skill_id"].startswith("CONTROL_")
    assert "swap" in skill["description"].lower()


def test_demo_run_matches_all_four_hypotheses():
    rows = run_cases(make_synthetic_demo(), demo_judge)
    summary = summarize(rows)
    assert len(rows) == 5
    assert summary["labeled_control_decisions"] == 4
    assert summary["control_matches"] == 4
    assert summary["control_match_rate"] == 1.0
    assert summary["by_control"]["borderline_transfer_unlabeled"]["matched_hypothesis"] is None
    assert summary["parsed_or_empty_response_rejections"] == 0


def test_golden_answers_never_sent_to_judge():
    seen = []
    def fake_model(prompt):
        seen.append(prompt)
        return json.dumps({"applicable": False, "reason": "test"})
    rows = run_cases(make_synthetic_demo(), fake_model)
    assert len(rows) == 5
    assert len(seen) == 5
    assert all("DO NOT SEND THIS TO THE JUDGE" not in p for p in seen)


def test_invalid_model_json_rejections_counted_separately():
    rows = run_cases(make_synthetic_demo(), lambda prompt: "not JSON")
    stats = summarize(rows)
    assert stats["parsed_or_empty_response_rejections"] == 5
    assert stats["control_matches"] == 2  # naive rejection is not a good judge


def test_missing_required_skill_gives_clear_error():
    try:
        get_skill([{"name": "something else"}], "Analyze Positional Constraints")
    except ValueError as e:
        assert "Analyze Positional Constraints" in str(e)
    else:
        raise AssertionError("Expected a helpful missing-skill error")


def test_save_writes_csv_and_json(tmp_path):
    rows = run_cases(make_synthetic_demo(), demo_judge)
    stats = summarize(rows)
    csv_path, json_path = save(rows, stats, tmp_path / "run")
    with csv_path.open(newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == 5
    assert saved[-1]["expected_applicable"] == "UNLABELED"
    assert json.loads(json_path.read_text())["control_matches"] == 4


def test_live_loads_validation_and_dev_only(monkeypatch, tmp_path):
    """Verify split separation without needing actual BBH files or API calls."""
    from experiments import validate_applicability_controls as module
    from src import dataset
    from src.skill_library import SkillLibrary
    lib_path = tmp_path / "skills.json"
    SkillLibrary([
        {"skill_id": "skill_001", "name": "Analyze Positional Constraints", "description": "Arrange fixed objects"},
        {"skill_id": "skill_006", "name": "Assign Initial Positions", "description": "Set fixed positions"},
    ]).save(lib_path)
    seen = []
    def fake_split(family, split):
        seen.append((family, split))
        return [{"id": f"{family}:{i}", "input": "question", "config": c}
                for i,c in enumerate(("three_objects", "five_objects", "seven_objects"))]
    monkeypatch.setattr(dataset, "load_split", fake_split)
    cases = module.load_live_cases(lib_path, 3, True)
    assert seen == [("logical_deduction", "validation"), ("tracking_shuffled_objects", "dev")]
    assert len(cases) == 15
    assert sum(c["expected"] is None for c in cases) == 3
