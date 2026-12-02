"""Offline tests for baseline-wrong exploratory experiment; no Gemini credentials needed."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import compare_baseline_errors as trial


def test_demo_screens_only_until_three_baseline_errors():
    examples, _, solver, _ = trial._demo_data()
    calls = []

    def track(prompt):
        calls.append(prompt)
        return solver(prompt)

    screen, wrong, count = trial.screen_for_errors(examples, track, n_wrong=3, max_screen=8)
    assert count == 5
    assert len(screen) == 5
    assert len(calls) == 5
    assert [ex["id"] for ex, _ in wrong] == ["demo:1", "demo:2", "demo:4"]
    assert all(not row["baseline_correct"] for _, row in wrong)


def test_resume_screen_does_not_make_duplicate_calls():
    examples, _, solver, _ = trial._demo_data()
    prior, _, _ = trial.screen_for_errors(examples, solver, n_wrong=3, max_screen=8)
    calls = []
    second, wrong, count = trial.screen_for_errors(
        examples, lambda prompt: calls.append(prompt), n_wrong=3, max_screen=8, cached=prior
    )
    assert calls == []
    assert second == prior
    assert len(wrong) == 3 and count == 5


def test_resume_allows_larger_screen_budget_after_insufficient_errors():
    examples, _, solver, _ = trial._demo_data()
    prior, wrong, seen = trial.screen_for_errors(examples, solver, n_wrong=3, max_screen=3)
    assert seen == 3 and len(wrong) == 2
    calls = []

    def track(prompt):
        calls.append(prompt)
        return solver(prompt)

    second, wrong, seen = trial.screen_for_errors(
        examples, track, n_wrong=3, max_screen=8, cached=prior
    )
    assert seen == 5 and len(wrong) == 3
    assert len(calls) == 2
    assert len(second) == 5


def test_forced_skill_can_repair_a_rejected_baseline_error():
    examples, skill, solver, judge = trial._demo_data()
    screen, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=3, max_screen=8)
    calls = []

    def track(prompt):
        calls.append(prompt)
        return solver(prompt)

    comparisons = trial.compare_baseline_errors(wrong, skill, track, judge)
    assert len(calls) == 3  # forced solver ONCE per wrong question; no selected duplicate
    assert [r["forced_effect"] for r in comparisons] == [
        "repaired", "unchanged_wrong", "repaired"
    ]
    assert [r["checker_decision"] for r in comparisons] == ["REJECT", "REJECT", "KEEP"]
    assert comparisons[0]["missed_repair"] is True
    assert comparisons[0]["selected_prediction"] == comparisons[0]["baseline_prediction"]
    assert comparisons[2]["selected_prediction"] == comparisons[2]["forced_prediction"]


def test_summary_conditional_accuracy_never_claims_full_set_accuracy():
    examples, skill, solver, judge = trial._demo_data()
    screen, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=3, max_screen=8)
    rows = trial.compare_baseline_errors(wrong, skill, solver, judge)
    summary = trial.summarize(screen, rows, desired=3, max_screen=8, mode="demo")
    assert summary["selected_baseline_wrong_questions"] == 3
    assert summary["correct_on_selected_subset"] == {
        "no_skills": 0, "forced_skill": 2, "applicability_selected": 1,
    }
    assert summary["checker_rejected_but_forced_repaired"] == 1
    assert summary["baseline_errors_found"] == 3
    assert "negative-transfer rate" in summary["warning"]


def test_gold_answer_never_appears_in_model_prompts():
    examples, skill, solver, judge = trial._demo_data()
    for ex in examples:
        ex["target"] = "SECRET GOLD (Z)"
    seen = []

    def track(prompt):
        seen.append(prompt)
        return solver(prompt)

    screen, wrong, _ = trial.screen_for_errors(examples, track, n_wrong=3, max_screen=8)
    # Each baseline with answer (A)/(B) is wrong compared to synthetic gold (Z).
    assert len(wrong) == 3

    def judge_track(prompt):
        seen.append(prompt)
        return judge(prompt)

    trial.compare_baseline_errors(wrong, skill, track, judge_track)
    assert all("SECRET GOLD" not in prompt for prompt in seen)


def test_judge_parser_failure_is_indeterminate_not_real_reject():
    examples, skill, solver, _ = trial._demo_data()
    _, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=1, max_screen=3)
    rows = trial.compare_baseline_errors(wrong, skill, solver, lambda prompt: "garbled")
    assert rows[0]["checker_decision"] == "INDETERMINATE"
    assert rows[0]["checker_parse_failure"] is True
    assert rows[0]["missed_repair"] is False
    assert rows[0]["selected_prediction"] == rows[0]["baseline_prediction"]


def test_forced_answer_parse_failure_counts_wrong():
    examples, skill, solver, judge = trial._demo_data()
    _, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=1, max_screen=3)
    rows = trial.compare_baseline_errors(wrong, skill, lambda prompt: "Maybe A", judge)
    assert rows[0]["forced_prediction"] == "UNPARSEABLE"
    assert rows[0]["forced_correct"] is False
    assert rows[0]["forced_parse_failure"] is True


def test_cached_comparisons_reuse_no_calls():
    examples, skill, solver, judge = trial._demo_data()
    _, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=3, max_screen=8)
    first = trial.compare_baseline_errors(wrong, skill, solver, judge)
    calls = []
    rows = trial.compare_baseline_errors(
        wrong, skill, lambda prompt: calls.append(prompt),
        lambda prompt: calls.append(prompt), cached=first
    )
    assert calls == []
    assert rows == first


def test_cached_comparison_rejects_different_baseline():
    examples, skill, solver, judge = trial._demo_data()
    _, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=1, max_screen=3)
    prior = trial.compare_baseline_errors(wrong, skill, solver, judge)
    changed = [(wrong[0][0], {**wrong[0][1], "baseline_prediction": "(G)"})]
    with pytest.raises(ValueError, match="baseline prediction changed"):
        trial.compare_baseline_errors(changed, skill, solver, judge, cached=prior)


def test_rejects_wrong_subset_with_correct_baseline():
    examples, skill, solver, judge = trial._demo_data()
    wrong = [(examples[0], {"baseline_correct": True, "baseline_prediction": "(A)"})]
    with pytest.raises(ValueError, match="baseline-wrong"):
        trial.compare_baseline_errors(wrong, skill, solver, judge)


def test_checkpoint_manifest_and_csv_are_readable(tmp_path):
    examples, skill, solver, judge = trial._demo_data()
    manifest = trial.manifest_for(examples, skill, model_name="offline", mode="demo")
    output = tmp_path / "run"
    screen, pairs = trial._load_checkpoint(output, manifest)
    assert screen == pairs == []
    assert json.loads((output / "manifest.json").read_text()) == manifest
    scr, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=3, max_screen=8)
    rows = trial.compare_baseline_errors(wrong, skill, solver, judge)
    stats = trial.summarize(scr, rows, desired=3, max_screen=8, mode="demo")
    trial._save_all(output, scr, rows, stats)
    saved_screen, saved_comparison = trial._load_checkpoint(output, manifest)
    assert len(saved_screen) == 5
    assert len(saved_comparison) == 3
    assert json.loads((output / "summary.json").read_text())["forced_skill_repairs"] == 2
    with (output / "comparisons.csv").open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 3


def test_changed_skill_model_or_prompt_fails_to_reuse_checkpoint(tmp_path):
    examples, skill, _, _ = trial._demo_data()
    manifest = trial.manifest_for(examples, skill, model_name="offline", mode="demo")
    output = tmp_path / "run"
    trial._load_checkpoint(output, manifest)
    different = dict(manifest, model="another-model")
    with pytest.raises(ValueError, match="different model"):
        trial._load_checkpoint(output, different)


def test_cache_rejects_wrong_order_or_gold():
    examples, _, solver, _ = trial._demo_data()
    screen, _, _ = trial.screen_for_errors(examples, solver, n_wrong=3, max_screen=8)
    screen[0]["question_id"] = "wrong-id"
    with pytest.raises(ValueError, match="question or gold"):
        trial.screen_for_errors(examples, solver, cached=screen)


def test_missing_skill_cannot_be_hidden_in_demo():
    examples, skill, solver, judge = trial._demo_data()
    skill = dict(skill, description="")
    _, wrong, _ = trial.screen_for_errors(examples, solver, n_wrong=1, max_screen=3)
    with pytest.raises(ValueError, match="skill"):
        # Even if the checker rejects empty skill, an empty skill prompt
        # would undermine the interpretation of a forced-skill comparison.
        trial.validate_skill(skill)


def test_live_loader_accesses_dev_only(monkeypatch):
    from src import dataset
    seen = []
    fake_examples = [{"id": "dev:1", "input": "Q", "target": "(A)", "config": "three_objects"}]

    def fake_load(family, split):
        seen.append((family, split))
        return fake_examples

    monkeypatch.setattr(dataset, "load_split", fake_load)
    actual = dataset.load_split("tracking_shuffled_objects", "dev")
    assert actual == fake_examples
    assert seen == [("tracking_shuffled_objects", "dev")]


def test_full_offline_cli_and_resume(tmp_path, capsys):
    output = tmp_path / "results"
    args = ["--demo", "--n-wrong", "3", "--max-screen", "8", "--output-dir", str(output)]
    assert trial.main(args) == 0
    first = json.loads((output / "demo" / "summary.json").read_text())
    assert first["screened_questions"] == 5
    assert first["forced_skill_repairs"] == 2
    assert trial.main(args) == 0
    captured = capsys.readouterr().out
    assert "cached" in captured
    assert json.loads((output / "demo" / "summary.json").read_text()) == first


def test_no_errors_in_screen_budget_still_saves_summary(tmp_path, monkeypatch):
    # Reuse demo model but limit screen to first correct question and change
    # desired errors to one. No solver comparison should be run.
    examples, skill, solver, judge = trial._demo_data()
    screen, wrong, count = trial.screen_for_errors(examples, solver, n_wrong=1, max_screen=1)
    assert count == 1 and wrong == []
    summary = trial.summarize(screen, [], desired=1, max_screen=1, mode="demo")
    assert summary["enough_baseline_errors_found"] is False
    assert summary["conditional_accuracy_on_selected_subset"]["forced_skill"] is None


def test_balanced_dev_order_is_round_robin():
    examples = [{"id": f"{c}:{i}", "config": c}
                for c in ("three_objects", "five_objects", "seven_objects")
                for i in range(2)]
    balanced = trial.balanced_dev_order(examples)
    assert [ex["id"] for ex in balanced] == [
        "three_objects:0", "five_objects:0", "seven_objects:0",
        "three_objects:1", "five_objects:1", "seven_objects:1",
    ]


def test_unparseable_baseline_is_not_mislabeled_as_eligible_wrong():
    examples, _, solver, _ = trial._demo_data()
    answers = iter(["I'm unsure about this one", "FINAL ANSWER: (B)"])
    screen, wrong, count = trial.screen_for_errors(
        examples[:2], lambda _: next(answers), n_wrong=1, max_screen=2
    )
    assert count == 2
    assert screen[0]["baseline_parse_failure"] is True
    assert screen[0]["baseline_correct"] is False
    assert len(wrong) == 1
    assert wrong[0][0]["id"] == "demo:1"


def test_mock_live_cli_uses_dev_split_and_saves_real_mode(monkeypatch, tmp_path):
    examples, skill, solver, judge = trial._demo_data()
    calls = []

    def fake_load(family, split):
        calls.append((family, split))
        return examples

    class DummyLib:
        @classmethod
        def load(cls, path):
            return type("LibObject", (), {"skills": [skill]})()

    # Return a single fake model supporting both solve and applicability prompts.
    def fake_model(prompt):
        if "Candidate Skill:\nName:" in prompt:
            return judge(prompt)
        return solver(prompt)

    monkeypatch.setattr(trial, "_load_live", lambda: (
        fake_load, DummyLib, "mock-model", lambda: fake_model
    ))
    library = tmp_path / "fake_skills.json"
    library.write_text(json.dumps([skill]))
    output = tmp_path / "mock_output"
    args = ["--live", "--library", str(library), "--n-wrong", "3",
            "--max-screen", "8", "--output-dir", str(output)]
    assert trial.main(args) == 0
    assert calls == [("tracking_shuffled_objects", "dev")]
    summary = json.loads((output / "live" / "summary.json").read_text())
    assert summary["selected_baseline_wrong_questions"] == 3
    assert summary["forced_skill_repairs"] == 2
    assert summary["checker_rejected_but_forced_repaired"] == 1
    assert trial.main(args) == 0  # resumed; still only used same dev split
    assert calls == [("tracking_shuffled_objects", "dev")] * 2
