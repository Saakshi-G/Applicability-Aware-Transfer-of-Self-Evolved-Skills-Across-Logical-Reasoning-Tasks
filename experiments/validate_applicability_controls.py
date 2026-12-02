"""Validate the existing applicability checker using positive/negative controls.

Run from the repository root on the applicability-check branch:

    # Offline smoke test: synthetic questions, fake model, no API costs.
    python experiments/validate_applicability_controls.py --demo

    # Real Gemini decisions on BBH *validation/development* (NOT final test):
    python experiments/validate_applicability_controls.py --live \
        --library skills/library_ungated_qwen3b_final.json --n 3

For each question we check (1) an evolved fixed-ordering skill and (2) a
synthetic swap-tracking skill.  The swap skill is intentionally NOT a learned
skill; it is a positive control to check that the judge can ever say YES.
Optionally, we separately inspect 'Assign Initial Positions' on swap tasks as
an ambiguous transfer case (no ground-truth label assigned).

Hypothesized expected decisions are useful diagnostic controls, NOT manual
ground-truth labels and NOT evidence of downstream solver accuracy.
No gold answer text is given to the applicability checker.  Output is saved to
results/applicability_controls/{demo|live}/.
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

from src.applicability import check_applicability

CONFIGS = ("three_objects", "five_objects", "seven_objects")
CSV_FIELDS = (
    "question_id", "task", "split", "config", "control_type", "skill_source",
    "skill_id", "skill_name", "expected_applicable", "model_applicable",
    "matches_expectation", "reason",
)


def balanced_examples(examples, n):
    """Pick from three/five/seven-object groups in round-robin order."""
    by_config = {config: [] for config in CONFIGS}
    for item in examples:
        by_config.setdefault(item.get("config", "unknown"), []).append(item)
    config_order = list(CONFIGS) + sorted(set(by_config) - set(CONFIGS))
    indexes = {name: 0 for name in config_order}
    output = []
    while len(output) < n:
        made_progress = False
        for name in config_order:
            pos = indexes[name]
            if pos < len(by_config[name]) and len(output) < n:
                output.append(by_config[name][pos])
                indexes[name] += 1
                made_progress = True
        if not made_progress:
            break
    return output


def get_skill(skills, name, *, required=True):
    found = next((s for s in skills if s.get("name", "").casefold() == name.casefold()), None)
    if found is None and required:
        raise ValueError(f"Required skill '{name}' not found in the selected library.")
    return found


def swap_control_skill():
    """Synthetic diagnostic control only: not an evolved/source-task skill."""
    return {
        "skill_id": "CONTROL_swap_tracking_NOT_EVOLVED",
        "name": "Track Sequential Swaps",
        "description": (
            "Record the initial owner of each object. Process each swap in the "
            "order given, updating ownership after every exchange. Then read "
            "the requested final object's owner from the updated state."
        ),
        "applies_when": "A problem asks who holds an object after a sequence of swaps.",
        "does_not_apply_when": (
            "The objects have fixed positions inferred from before/after clues, "
            "with no swaps or time-ordered changes."
        ),
    }


def make_cases(logical_examples, shuffled_examples, fixed_skill, *, borderline_skill=None):
    """Use the SAME learned fixed-ordering skill for the positive and negative controls."""
    synthetic_swap = swap_control_skill()
    cases = []

    def add(example, task, split, skill, kind, expected, source):
        cases.append({
            "example": example,
            "task": task,
            "split": split,
            "skill": skill,
            "control_type": kind,
            "expected": expected,
            "skill_source": source,
        })

    for example in logical_examples:
        add(example, "logical_deduction", "validation", fixed_skill,
            "source_positive", True, "evolved")
        add(example, "logical_deduction", "validation", synthetic_swap,
            "source_negative", False, "synthetic_control")

    for example in shuffled_examples:
        add(example, "tracking_shuffled_objects", "dev", fixed_skill,
            "target_negative", False, "evolved")
        add(example, "tracking_shuffled_objects", "dev", synthetic_swap,
            "target_positive", True, "synthetic_control")
        if borderline_skill is not None:
            add(example, "tracking_shuffled_objects", "dev", borderline_skill,
                "borderline_transfer_unlabeled", None, "evolved")

    return cases


def run_cases(cases, llm, *, on_row=None):
    """Call the real checker; never expose example['target'] to the model."""
    rows = []
    for i, case in enumerate(cases, 1):
        ex = case["example"]
        result = check_applicability(ex["input"], case["skill"], llm=llm)
        expected = case["expected"]
        decision = bool(result["applicable"])
        row = {
            "question_id": ex["id"],
            "task": case["task"],
            "split": case["split"],
            "config": ex.get("config", "synthetic"),
            "control_type": case["control_type"],
            "skill_source": case["skill_source"],
            "skill_id": result["skill_id"],
            "skill_name": result["skill_name"],
            "expected_applicable": "UNLABELED" if expected is None else str(expected),
            "model_applicable": decision,
            "matches_expectation": "UNLABELED" if expected is None else decision == expected,
            "reason": result["reason"],
        }
        rows.append(row)
        print(
            f"[{i}/{len(cases)}] {row['control_type']}: "
            f"{row['skill_name']} -> {'KEEP' if decision else 'REJECT'}"
            + (" (exploratory)" if expected is None else
               (" (matches expected)" if decision == expected else " (DIFFERS from expected)")),
            flush=True,
        )
        if on_row is not None:
            on_row(row)
    return rows


def summarize(rows):
    labeled = [r for r in rows if r["expected_applicable"] != "UNLABELED"]
    counts = Counter(r["control_type"] for r in rows)
    group_summary = {}
    for kind in counts:
        group = [r for r in rows if r["control_type"] == kind]
        group_summary[kind] = {
            "decisions": len(group),
            "kept": sum(r["model_applicable"] for r in group),
            "rejected": sum(not r["model_applicable"] for r in group),
            "matched_hypothesis": (
                sum(r["matches_expectation"] is True for r in group)
                if kind != "borderline_transfer_unlabeled" else None
            ),
        }
    return {
        "total_decisions": len(rows),
        "labeled_control_decisions": len(labeled),
        "control_matches": sum(r["matches_expectation"] is True for r in labeled),
        "control_match_rate": (
            sum(r["matches_expectation"] is True for r in labeled) / len(labeled)
            if labeled else None
        ),
        "parsed_or_empty_response_rejections": sum(
            "could not parse" in r["reason"].lower()
            or "invalid applicability value" in r["reason"].lower()
            or "empty llm response" in r["reason"].lower()
            for r in rows
        ),
        "by_control": group_summary,
        "interpretation_warning": (
            "Expected decisions are hypotheses for diagnostic controls, not "
            "expert-labeled ground truth. A control match rate is not solver "
            "accuracy, skill usefulness, or transfer performance. The synthetic "
            "swap skill was NOT learned from Logical Deduction."
        ),
    }


def save(rows, summary, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "decisions.csv"
    summary_path = folder / "summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return csv_path, summary_path


def make_synthetic_demo():
    static = {
        "skill_id": "skill_001", "name": "Analyze Positional Constraints",
        "description": "Use relative-position clues to arrange objects in a fixed order.",
        "applies_when": "Objects have a fixed order described by relative clues.",
        "does_not_apply_when": "The problem requires tracking changing ownership over swaps.",
    }
    borderline = {
        "skill_id": "skill_006", "name": "Assign Initial Positions",
        "description": "Use known initial positions to infer other fixed positions.",
        "applies_when": "There is a fixed order with partially known initial positions.",
        "does_not_apply_when": "Every initial position is explicitly provided.",
    }
    logical = [{"id": "synthetic:logical", "config": "three_objects",
                "input": "In a fixed line, the owl is left of the cat. Who stands first?",
                "target": "DO NOT SEND THIS TO THE JUDGE"}]
    shuffled = [{"id": "synthetic:swaps", "config": "three_objects",
                 "input": "Alice and Bob swap the balls they hold. Who holds the red ball afterward?",
                 "target": "DO NOT SEND THIS TO THE JUDGE"}]
    return make_cases(logical, shuffled, static, borderline_skill=borderline)


def demo_judge(prompt):
    """Hardcoded offline labeler: verifies wiring, NOT real model judgments."""
    # The original applicability_check.txt has these exact two sections.
    question = prompt.split("Question:\n", 1)[-1].split("\nCandidate Skill:", 1)[0].lower()
    skill_block = prompt.split("\nCandidate Skill:", 1)[-1]
    fixed = "Name: Analyze Positional Constraints" in skill_block
    swap = "Name: Track Sequential Swaps" in skill_block
    order_question = "fixed line" in question
    accepted = (fixed and order_question) or (swap and not order_question)
    return json.dumps({"applicable": accepted, "reason": "Synthetic deterministic label; NOT a Gemini decision."})


def load_live_cases(path, n, include_borderline):
    from src.dataset import load_split
    from src.skill_library import SkillLibrary
    if not path.is_file():
        raise SystemExit(f"Skill library file missing: {path}")
    skills = SkillLibrary.load(path).skills
    if not skills:
        raise SystemExit(f"Skill library is empty: {path}")
    fixed = get_skill(skills, "Analyze Positional Constraints")
    borderline = get_skill(skills, "Assign Initial Positions", required=False) if include_borderline else None

    # Only validation/development samples, never the final held-out test.
    logical = balanced_examples(load_split("logical_deduction", "validation"), n)
    shuffled = balanced_examples(load_split("tracking_shuffled_objects", "dev"), n)
    if len(logical) < n or len(shuffled) < n:
        raise SystemExit("Not enough validation/development questions in saved splits.")
    return make_cases(logical, shuffled, fixed, borderline_skill=borderline)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--demo", action="store_true", help="Offline synthetic smoke test, no Gemini")
    modes.add_argument("--live", action="store_true", help="Real Gemini evaluation on saved BBH validation/dev")
    parser.add_argument("--library", type=Path,
                        default=ROOT / "skills" / "library_ungated_qwen3b_final.json")
    parser.add_argument("--n", type=int, default=3,
                        help="Questions per task (3 gives one 3-, 5-, and 7-object example)")
    parser.add_argument("--skip-borderline", action="store_true",
                        help="Skip the exploratory Assign Initial Positions transfer case")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "applicability_controls")
    args = parser.parse_args(argv)
    if not 1 <= args.n <= 50:
        parser.error("--n must be between 1 and 50")

    if args.demo:
        cases = make_synthetic_demo()
        judge = demo_judge
        output = args.output_dir / "demo"
        label = "OFFLINE SYNTHETIC SMOKE TEST (not model results)"
    else:
        cases = load_live_cases(args.library, args.n, not args.skip_borderline)
        from src.llm import get_llm
        judge = get_llm()
        output = args.output_dir / "live"
        label = "REAL GEMINI BBH VALIDATION/DEV CONTROL CHECK"

    print(f"\n{label}", flush=True)
    print(f"Model decisions to evaluate: {len(cases)}", flush=True)
    # Save each completed decision, even if a later API call fails.
    completed = []

    def autosave(row):
        completed.append(row)
        partial = summarize(completed)
        partial["partial_run"] = len(completed) != len(cases)
        partial["mode"] = label
        save(completed, partial, output)

    rows = run_cases(cases, judge, on_row=autosave)
    summary = summarize(rows)
    summary["mode"] = label
    summary["partial_run"] = False
    if args.live:
        summary["library_file"] = str(args.library)
        summary["data_splits"] = {
            "logical_deduction": "validation",
            "tracking_shuffled_objects": "dev",
        }
    csv_path, json_path = save(rows, summary, output)
    print(f"\nControl decisions matching expectations: "
          f"{summary['control_matches']}/{summary['labeled_control_decisions']}")
    print(f"Parsing/empty-response rejection count: {summary['parsed_or_empty_response_rejections']}")
    print("Results CSV:", csv_path)
    print("Summary JSON:", json_path)
    print("NOTE: Matching expectations does NOT prove the skill helps solver accuracy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
