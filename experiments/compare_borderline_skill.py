"""Compare baseline vs forced borderline skill on the SAME BBH development questions.

This *diagnostic* experiment follows the earlier applicability-controls run.
The original checker rejected 'Assign Initial Positions' on three Tracking
Shuffled Objects development questions.  For precisely those question IDs,
compare:

  no_skills:          solve with the normal prompt and no skill text
  forced_skill:       solve with 'Assign Initial Positions' always included
  applicability:      include the skill only if the PREVIOUS checker kept it

The previous checker decisions are loaded from its saved CSV.  No extra
applicability calls are made, and an identical solver prompt is run only ONCE.
This avoids conflating stochastic duplicate runs with skill transfer.

Run from repository root on the applicability-check branch:

  python experiments/compare_borderline_skill.py --demo

  python experiments/compare_borderline_skill.py --live \\
    --library skills/library_ungated_qwen3b_final.json \\
    --decisions results/applicability_controls/live/decisions.csv --n 3

The --demo mode uses fake examples and a deterministic fake model.  The --live
mode calls the real model using src.llm.get_llm().  This script uses BBH's DEV
split only, never held-out final test questions, and only passes the QUESTION
(not the gold answer) to the solver.  With three examples, findings are
exploratory, NOT a statistically significant transfer result.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_prompt, extract_answer, is_correct
from experiments.validate_applicability_controls import balanced_examples, get_skill

DEFAULT_LIBRARY = ROOT / "skills" / "library_ungated_qwen3b_final.json"
DEFAULT_DECISIONS = ROOT / "results" / "applicability_controls" / "live" / "decisions.csv"
DEFAULT_OUTPUT = ROOT / "results" / "borderline_skill_comparison"
CSV_FIELDS = (
    "question_id", "config", "skill_id", "skill_name", "checker_kept",
    "checker_reason", "gold_answer", "no_skills_prediction", "no_skills_correct",
    "forced_skill_prediction", "forced_skill_correct", "selected_prediction",
    "selected_correct", "skill_effect", "selected_reused_no_skills",
    "solver_parse_failure_no_skills", "solver_parse_failure_forced",
)
INVALID_JUDGE_REASONS = (
    "could not parse applicability decision",
    "invalid applicability value",
    "empty llm response",
)


def read_borderline_decisions(path):
    """Load the checker decisions from the user's previous *real* control run.

    Strict parsing and ID matching ensure we don't accidentally reuse decisions
    from different examples, different skills, or an incomplete control run.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(
            f"Control decisions CSV not found: {path}\n"
            "First run validate_applicability_controls.py --live --n 3."
        )
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        needed = {"question_id", "control_type", "skill_id", "skill_name",
                  "model_applicable", "reason", "task", "split"}
        if not needed.issubset(set(reader.fieldnames or [])):
            raise ValueError("Decisions CSV lacks required control columns.")
        rows = [r for r in reader if r["control_type"] == "borderline_transfer_unlabeled"]

    if not rows:
        raise ValueError("No borderline_transfer_unlabeled decisions in the CSV.")
    decisions = {}
    for row in rows:
        qid = row["question_id"]
        if qid in decisions:
            raise ValueError(f"Duplicate borderline decision for {qid}.")
        if row["task"] != "tracking_shuffled_objects" or row["split"] != "dev":
            raise ValueError(f"Not a Tracking Shuffled Objects dev decision: {qid}.")
        raw = row["model_applicable"].strip().lower()
        if raw not in ("true", "false"):
            raise ValueError(f"Invalid checker decision for {qid}: {raw!r}")
        reason = row.get("reason", "")
        if any(flag in reason.lower() for flag in INVALID_JUDGE_REASONS):
            raise ValueError(f"Checker parse/empty response for {qid}; cannot interpret rejection.")
        decisions[qid] = {
            "kept": raw == "true",
            "skill_id": row["skill_id"],
            "skill_name": row["skill_name"],
            "reason": reason,
        }
    return decisions


def prepare_cases(examples, skill, decisions):
    """Create paired comparisons, verifying exact question/skill identity."""
    if not skill or skill.get("name") != "Assign Initial Positions":
        raise ValueError("Expected the learned skill named 'Assign Initial Positions'.")
    cases = []
    for example in examples:
        qid = example["id"]
        if qid not in decisions:
            raise ValueError(
                f"Missing previous applicability verdict for {qid}. "
                "Use the SAME --n and saved split as the control experiment."
            )
        verdict = decisions[qid]
        if (verdict["skill_id"] != str(skill.get("skill_id", ""))
                or verdict["skill_name"] != skill["name"]):
            raise ValueError(
                f"Skill mismatch for {qid}. The control run used "
                f"{verdict['skill_id']} / {verdict['skill_name']} instead of "
                f"{skill.get('skill_id')} / {skill['name']}."
            )
        cases.append({"example": example, "skill": skill, "verdict": verdict})
    return cases


def effect_name(no_skills_correct, forced_correct):
    """Paired accuracy change when the skill is forced."""
    if not no_skills_correct and forced_correct:
        return "repaired"
    if no_skills_correct and not forced_correct:
        return "broken"
    return "unchanged_correct" if no_skills_correct else "unchanged_wrong"


def run_comparison(cases, llm, *, on_row=None):
    """For each question, call solver once per unique prompt (normally twice)."""
    out = []
    for index, case in enumerate(cases, 1):
        example, skill, verdict = case["example"], case["skill"], case["verdict"]
        question, gold = example["input"], example["target"]
        plain_prompt = build_prompt(question, skills=[])
        forced_prompt = build_prompt(question, skills=[skill])
        if plain_prompt == forced_prompt:
            raise ValueError("The forced-skill prompt must differ from no-skills prompt.")

        # Always solve both genuinely distinct conditions. Reuse the *exact*
        # result of whichever prompt the cached applicability verdict selects.
        raw_plain = llm(plain_prompt)
        raw_forced = llm(forced_prompt)
        pred_plain = extract_answer(raw_plain)
        pred_forced = extract_answer(raw_forced)
        correct_plain = is_correct(pred_plain, gold)
        correct_forced = is_correct(pred_forced, gold)
        kept = verdict["kept"]
        chosen_prediction = pred_forced if kept else pred_plain
        chosen_correct = correct_forced if kept else correct_plain
        row = {
            "question_id": example["id"],
            "config": example.get("config", "unknown"),
            "skill_id": skill["skill_id"],
            "skill_name": skill["name"],
            "checker_kept": kept,
            "checker_reason": verdict["reason"],
            "gold_answer": gold,
            "no_skills_prediction": pred_plain or "UNPARSEABLE",
            "no_skills_correct": correct_plain,
            "forced_skill_prediction": pred_forced or "UNPARSEABLE",
            "forced_skill_correct": correct_forced,
            "selected_prediction": chosen_prediction or "UNPARSEABLE",
            "selected_correct": chosen_correct,
            "skill_effect": effect_name(correct_plain, correct_forced),
            "selected_reused_no_skills": not kept,
            "solver_parse_failure_no_skills": pred_plain is None,
            "solver_parse_failure_forced": pred_forced is None,
        }
        out.append(row)
        if on_row:
            on_row(row)
        print(
            f"[{index}/{len(cases)}] {row['config']} {row['question_id']}: "
            f"no skill {pred_plain or 'NO ANSWER'} ({'correct' if correct_plain else 'wrong'}), "
            f"forced {pred_forced or 'NO ANSWER'} ({'correct' if correct_forced else 'wrong'}); "
            f"effect={row['skill_effect']} | checker="
            f"{'KEEP' if kept else 'REJECT'}",
            flush=True,
        )
    return out


def summarize(rows, *, expected_count=None, mode="unspecified"):
    """Summarize paired solver performance, not just the judge's acceptance."""
    n = len(rows)
    baseline_correct = sum(r["no_skills_correct"] for r in rows)
    forced_correct = sum(r["forced_skill_correct"] for r in rows)
    selected_correct = sum(r["selected_correct"] for r in rows)
    effects = Counter(r["skill_effect"] for r in rows)
    return {
        "mode": mode,
        "questions_completed": n,
        "questions_planned": expected_count if expected_count is not None else n,
        "partial_run": expected_count is not None and n != expected_count,
        "split": "tracking_shuffled_objects:dev" if mode == "live" else "synthetic_demo",
        "skill_name": "Assign Initial Positions",
        "checker_kept": sum(r["checker_kept"] for r in rows),
        "checker_rejected": sum(not r["checker_kept"] for r in rows),
        "accuracy": {
            "no_skills": baseline_correct / n if n else None,
            "forced_skill": forced_correct / n if n else None,
            "applicability_selected": selected_correct / n if n else None,
        },
        "correct_counts": {
            "no_skills": baseline_correct,
            "forced_skill": forced_correct,
            "applicability_selected": selected_correct,
        },
        "forced_vs_no_skills": {
            "repaired": effects["repaired"],
            "broken": effects["broken"],
            "unchanged_correct": effects["unchanged_correct"],
            "unchanged_wrong": effects["unchanged_wrong"],
            "net_correct_change": forced_correct - baseline_correct,
            "positive_transfer_rate_given_baseline_wrong": (
                effects["repaired"] / (n - baseline_correct) if n > baseline_correct else None
            ),
            "negative_transfer_rate_given_baseline_correct": (
                effects["broken"] / baseline_correct if baseline_correct else None
            ),
        },
        "parse_failures": {
            "no_skills": sum(r["solver_parse_failure_no_skills"] for r in rows),
            "forced_skill": sum(r["solver_parse_failure_forced"] for r in rows),
        },
        "by_difficulty": {
            config: {
                "n": len(group),
                "no_skills_correct": sum(r["no_skills_correct"] for r in group),
                "forced_skill_correct": sum(r["forced_skill_correct"] for r in group),
                "applicability_selected_correct": sum(r["selected_correct"] for r in group),
            }
            for config in sorted({r["config"] for r in rows})
            for group in [[r for r in rows if r["config"] == config]]
        },
        "interpretation_warning": (
            "Tiny, exploratory DEV subset only; not a held-out final test. "
            "The checker verdicts are reused from the earlier control run; "
            "identical solver prompts reuse the same model response. "
            "Repaired/broken counts indicate solver accuracy changes on these "
            "questions; they do not establish causal reliability or significance."
        ),
    }


def save_results(rows, summary, output_dir):
    """Write CSV and JSON after each completed question and at the end."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "comparison.csv"
    summary_path = output_dir / "summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return csv_path, summary_path


def load_live_cases(library_path, decisions_path, n):
    from src.dataset import load_split
    from src.skill_library import SkillLibrary
    library_path = Path(library_path)
    if not library_path.is_file():
        raise ValueError(f"Skill library not found: {library_path}")
    skill = get_skill(SkillLibrary.load(library_path).skills, "Assign Initial Positions")
    examples = balanced_examples(load_split("tracking_shuffled_objects", "dev"), n)
    if len(examples) < n:
        raise ValueError(f"Expected {n} development examples, but only found {len(examples)}.")
    decisions = read_borderline_decisions(decisions_path)
    return prepare_cases(examples, skill, decisions)


def make_demo_cases():
    skill = {
        "skill_id": "skill_006", "name": "Assign Initial Positions",
        "description": "Infer initial positions from fixed-ordering clues.",
        "applies_when": "Fixed ordering tasks", "does_not_apply_when": "Swap tracking",
    }
    data = [
        ("synthetic:three", "three_objects", "CASE_ONE", "(A)", False),
        ("synthetic:five", "five_objects", "CASE_TWO", "(B)", False),
        ("synthetic:seven", "seven_objects", "CASE_THREE", "(C)", False),
    ]
    return prepare_cases(
        [{"id": qid, "config": conf, "input": question, "target": gold}
         for qid, conf, question, gold, _ in data],
        skill,
        {qid: {"kept": kept, "skill_id": skill["skill_id"],
               "skill_name": skill["name"], "reason": "Synthetic verdict"}
         for qid, _, _, _, kept in data},
    )


def demo_solver(prompt):
    """Deterministic example: one forced skill breaks, one repairs, one unchanged."""
    forced = "Learned reasoning skills:" in prompt
    if "CASE_ONE" in prompt:
        return "FINAL ANSWER: (B)" if forced else "FINAL ANSWER: (A)"
    if "CASE_TWO" in prompt:
        return "FINAL ANSWER: (B)" if forced else "FINAL ANSWER: (A)"
    if "CASE_THREE" in prompt:
        return "FINAL ANSWER: (C)"
    raise AssertionError("Unexpected demo question")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="Offline synthetic demo; no API calls")
    group.add_argument("--live", action="store_true", help="Real Gemini solver on the three dev cases")
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)
    parser.add_argument("--n", type=int, default=3,
                        help="Match --n from your earlier validation run; default 3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not 1 <= args.n <= 50:
        parser.error("--n must be between 1 and 50")

    if args.demo:
        cases, solver = make_demo_cases(), demo_solver
        output_dir = args.output_dir / "demo"
        label = "SYNTHETIC DEMO (NOT REAL MODEL PERFORMANCE)"
        mode = "demo"
    else:
        try:
            cases = load_live_cases(args.library, args.decisions, args.n)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        from src.llm import get_llm
        solver = get_llm()
        output_dir = args.output_dir / "live"
        label = "REAL GEMINI: NO SKILLS vs FORCED SKILL vs CHECKER-SELECTED"
        mode = "live"

    print(f"\n{label}", flush=True)
    print(f"Dev questions: {len(cases)}", flush=True)
    print(f"Solver requests: {2 * len(cases)} (reusing responses for identical prompts)", flush=True)

    completed = []
    def autosave(row):
        completed.append(row)
        stats = summarize(completed, expected_count=len(cases), mode=mode)
        save_results(completed, stats, output_dir)

    rows = run_comparison(cases, solver, on_row=autosave)
    summary = summarize(rows, expected_count=len(cases), mode=mode)
    if args.live:
        summary["library_file"] = str(args.library)
        summary["cached_judge_decisions"] = str(args.decisions)
    csv_path, summary_path = save_results(rows, summary, output_dir)
    print("\nCorrect answers by condition:", flush=True)
    for name, count in summary["correct_counts"].items():
        print(f"  {name}: {count}/{len(rows)}", flush=True)
    print("Forced skill repaired:", summary["forced_vs_no_skills"]["repaired"], flush=True)
    print("Forced skill broke:", summary["forced_vs_no_skills"]["broken"], flush=True)
    print("CSV:", csv_path, flush=True)
    print("Summary:", summary_path, flush=True)
    print("NOTE: Small development-only pilot; do not claim significance.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
