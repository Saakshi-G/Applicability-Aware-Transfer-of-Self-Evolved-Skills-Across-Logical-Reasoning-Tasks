"""Does the applicability checker miss helpful skills on baseline-wrong BBH dev questions?

Run from the repo root, on the existing applicability-check branch:

    python experiments/compare_baseline_errors.py --demo

    python experiments/compare_baseline_errors.py --live \
      --library skills/library_ungated_qwen3b_final.json \
      --n-wrong 3 --max-screen 20

The program:
  1. Screens ONLY Tracking Shuffled Objects DEV questions with no skills,
     balancing the order across 3/5/7-object difficulties.
  2. Retains up to --n-wrong questions whose parseable baseline answer was
     incorrect. Unparseable answers are counted separately, NOT selected.
  3. On each selected question asks the existing applicability checker about
     the learned 'Assign Initial Positions' skill, and solves with that skill
     FORCED into the solver prompt.
  4. Compares no-skills, forced-skill, and checker-selected predictions. The
     checker-selected condition reuses the answer from the *identical* solver
     prompt; there is no redundant third solver call.

Saved files in results/baseline_error_pilot/{live|demo}/:
    screen.csv       Every question screened, including baseline-correct ones
    comparisons.csv  Selected baseline-wrong pairs and model/verdict outcomes
    summary.json     Counts and CONDITIONAL accuracy (selected questions only)
    manifest.json    Model/prompt/library identity for safe resuming

Real calls are checkpointed after each completed question, so rerunning an
interrupted experiment resumes instead of re-sending completed requests.
The script deliberately does NOT use held-out test questions, and does NOT
include gold answers in prompts. The study is a *selected dev diagnostic*,
not an unbiased assessment of general transfer performance or significance.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.applicability import check_applicability
from src.baseline import SOLVE_PROMPT_PATH, build_prompt, extract_answer, is_correct

DEFAULT_LIBRARY = ROOT / "skills" / "library_ungated_qwen3b_final.json"
DEFAULT_OUTPUT = ROOT / "results" / "baseline_error_pilot"
SKILL_NAME = "Assign Initial Positions"
INVALID_JUDGE_REASONS = (
    "could not parse applicability decision",
    "invalid applicability value",
    "empty llm response",
)
CONFIGS = ("three_objects", "five_objects", "seven_objects")
SCREEN_FIELDS = (
    "question_id", "config", "gold_answer", "baseline_prediction",
    "baseline_correct", "baseline_parse_failure",
)
COMPARE_FIELDS = (
    "question_id", "config", "gold_answer", "skill_id", "skill_name",
    "baseline_prediction", "baseline_correct", "forced_prediction",
    "forced_correct", "checker_decision", "checker_reason",
    "checker_parse_failure", "selected_prediction", "selected_correct",
    "forced_effect", "missed_repair", "reused_identical_prompt",
    "forced_parse_failure",
)


def balanced_dev_order(examples):
    """Round-robin across 3-, 5-, and 7-object dev problems.

    Reuses the same initial per-difficulty ordering as the earlier controls
    experiment, without ever drawing from BBH's reserved or test sets.
    """
    groups = {config: [] for config in CONFIGS}
    for example in examples:
        groups.setdefault(example.get("config", "unknown"), []).append(example)
    order = list(CONFIGS) + sorted(set(groups) - set(CONFIGS))
    result = []
    for index in range(max((len(group) for group in groups.values()), default=0)):
        for config in order:
            if index < len(groups[config]):
                result.append(groups[config][index])
    return result


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_skill(skill):
    if not isinstance(skill, dict) or not skill.get("skill_id") or not skill.get("name") or not skill.get("description"):
        raise ValueError("A skill needs a skill_id, name, and nonempty description.")
    if skill["name"] != SKILL_NAME:
        raise ValueError(f"Expected the learned skill named {SKILL_NAME!r}.")


def manifest_for(examples, skill, *, model_name, mode):
    """Fingerprint *all inputs* that need to match before resuming prior runs."""
    return {
        "mode": mode,
        "model": model_name,
        "split": "tracking_shuffled_objects:dev" if mode == "live" else "synthetic_demo",
        "question_ids": [e["id"] for e in examples],
        "solver_prompt_sha256": _digest(SOLVE_PROMPT_PATH.read_text(encoding="utf-8")),
        "judge_prompt_sha256": _digest(
            (ROOT / "prompts" / "applicability_check.txt").read_text(encoding="utf-8")
        ),
        "skill_sha256": _digest(json.dumps(skill, sort_keys=True, ensure_ascii=False)),
        "skill_id": str(skill["skill_id"]),
        "skill_name": skill["name"],
    }


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write a temporary file then replace to reduce corrupted checkpoint risk.
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _read_csv(path, fields):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or []) != tuple(fields):
            raise ValueError(f"Existing checkpoint has unexpected columns: {path}")
        return list(reader)


def _boolean(raw, label):
    if isinstance(raw, bool):
        return raw
    if str(raw).lower() not in ("true", "false"):
        raise ValueError(f"Invalid cached {label}: {raw!r}")
    return str(raw).lower() == "true"


def _load_checkpoint(output, manifest):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                "Existing saved run uses different model, examples, prompt, or skill. "
                "Use a new --output-dir, or move the old results before rerunning."
            )
    else:
        # Never silently overwrite checkpoints if the manifest is missing.
        if (output / "screen.csv").exists() or (output / "comparisons.csv").exists():
            raise ValueError("Checkpoint files exist without manifest; use a fresh --output-dir.")
        output.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    screen = _read_csv(output / "screen.csv", SCREEN_FIELDS)
    comparison = _read_csv(output / "comparisons.csv", COMPARE_FIELDS)
    return screen, comparison


def _validate_cached_screen(examples, screen):
    if len(screen) > len(examples):
        raise ValueError("Checkpoint screens more questions than available examples.")
    for example, row in zip(examples, screen):
        if row["question_id"] != example["id"] or row["gold_answer"] != example["target"]:
            raise ValueError("Cached screening question or gold answer does not match saved split.")
        _boolean(row["baseline_correct"], "baseline_correct")
        _boolean(row["baseline_parse_failure"], "baseline_parse_failure")


def screen_for_errors(examples, llm, *, n_wrong=3, max_screen=20,
                      cached=None, on_screen=None):
    """Screen deterministic dev order; call llm only for uncached baselines."""
    if n_wrong <= 0 or max_screen <= 0:
        raise ValueError("n_wrong and max_screen must be positive")
    limit = min(max_screen, len(examples))
    rows = [dict(row) for row in (cached or [])]
    _validate_cached_screen(examples, rows)
    if len(rows) > limit:
        # Previously screened more than current budget. Keep first limit only.
        rows = rows[:limit]

    # A restored checkpoint may include later screens (e.g. user asks for fewer
    # baseline errors). Reuse the existing chronological prefix, no new calls.
    wrong = []
    seen = 0
    for index, ex in enumerate(examples[:limit]):
        if index < len(rows):
            row = rows[index]
        else:
            prompt = build_prompt(ex["input"], skills=[])
            raw = llm(prompt)
            pred = extract_answer(raw)
            correct = is_correct(pred, ex["target"])
            row = {
                "question_id": ex["id"], "config": ex.get("config", "unknown"),
                "gold_answer": ex["target"],
                "baseline_prediction": pred or "UNPARSEABLE",
                "baseline_correct": correct,
                "baseline_parse_failure": pred is None,
            }
            rows.append(row)
            if on_screen:
                on_screen(rows)
        seen += 1
        status = ("unparseable" if _boolean(row["baseline_parse_failure"], "baseline_parse_failure")
                  else ("correct" if _boolean(row["baseline_correct"], "baseline_correct") else "wrong"))
        source = "cached" if index < len(cached or []) else "real"
        print(f"[Screen {seen}/{limit}] {ex['id']}: "
              f"{row['baseline_prediction']} ({status}; {source})", flush=True)
        # A missing FINAL ANSWER is a format failure, not an established
        # incorrect multiple-choice answer; report but do not select it.
        if (not _boolean(row["baseline_correct"], "baseline_correct")
                and not _boolean(row["baseline_parse_failure"], "baseline_parse_failure")):
            wrong.append((ex, row))
        if len(wrong) >= n_wrong:
            break
    return rows, wrong, seen


def compare_baseline_errors(wrong_cases, skill, solver, judge, *, cached=None,
                            on_comparison=None):
    """Judge and force skill on pre-screened wrong cases; reuse identical solver result."""
    existing = {r["question_id"]: dict(r) for r in (cached or [])}
    expected_ids = {ex["id"] for ex, _ in wrong_cases}
    if set(existing) - expected_ids:
        raise ValueError("Cached comparisons contain questions not selected by the current screen.")
    out = []
    for index, (example, screen_row) in enumerate(wrong_cases, 1):
        qid = example["id"]
        if _boolean(screen_row["baseline_correct"], "baseline_correct"):
            raise ValueError("Comparisons must contain only baseline-wrong questions.")
        if qid in existing:
            row = existing[qid]
            if row["baseline_prediction"] != screen_row["baseline_prediction"]:
                raise ValueError(f"Cached comparison's baseline prediction changed for {qid}.")
            for key in ("baseline_correct", "forced_correct", "checker_parse_failure",
                        "selected_correct", "missed_repair", "reused_identical_prompt",
                        "forced_parse_failure"):
                row[key] = _boolean(row[key], key)
        else:
            # Judge the skill using only the question, not its gold answer.
            verdict = check_applicability(example["input"], skill, llm=judge)
            parse_fail = any(t in verdict["reason"].lower() for t in INVALID_JUDGE_REASONS)
            if parse_fail:
                checker_state = "INDETERMINATE"
                kept = False  # Explicit fail-closed fallback; not an actual judge NO.
            else:
                kept = bool(verdict["applicable"])
                checker_state = "KEEP" if kept else "REJECT"

            forced_prompt = build_prompt(example["input"], skills=[skill])
            no_prompt = build_prompt(example["input"], skills=[])
            if no_prompt == forced_prompt:
                raise ValueError("The skill didn't change the solver prompt.")
            raw_forced = solver(forced_prompt)
            pred_forced = extract_answer(raw_forced)
            correct_forced = is_correct(pred_forced, example["target"])
            pred_plain = screen_row["baseline_prediction"]
            pred_selected = pred_forced if kept else pred_plain
            # On a pre-screened baseline-wrong subset, adding a skill can
            # repair an answer or leave it wrong, never 'break' a correct one.
            row = {
                "question_id": qid,
                "config": example.get("config", "unknown"),
                "gold_answer": example["target"],
                "skill_id": skill["skill_id"],
                "skill_name": skill["name"],
                "baseline_prediction": pred_plain,
                "baseline_correct": False,
                "forced_prediction": pred_forced or "UNPARSEABLE",
                "forced_correct": correct_forced,
                "checker_decision": checker_state,
                "checker_reason": verdict["reason"],
                "checker_parse_failure": parse_fail,
                "selected_prediction": pred_selected,
                "selected_correct": correct_forced if kept else False,
                "forced_effect": "repaired" if correct_forced else "unchanged_wrong",
                "missed_repair": correct_forced and not kept and not parse_fail,
                "reused_identical_prompt": True,
                "forced_parse_failure": pred_forced is None,
            }
            if on_comparison:
                on_comparison(out + [row])
        out.append(row)
        print(f"[Compare {index}/{len(wrong_cases)}] {qid}: "
              f"no skills {row['baseline_prediction']} (wrong), "
              f"forced {row['forced_prediction']} "
              f"({'correct' if row['forced_correct'] else 'wrong'}), "
              f"checker {row['checker_decision']}, "
              f"effect {row['forced_effect']}", flush=True)
    return out


def summarize(screen_rows, comparison_rows, *, desired, max_screen, mode):
    evaluated = len(comparison_rows)
    repairs = sum(_boolean(r["forced_correct"], "forced_correct") for r in comparison_rows)
    selected_repairs = sum(_boolean(r["selected_correct"], "selected_correct") for r in comparison_rows)
    indeterminate = sum(_boolean(r["checker_parse_failure"], "checker_parse_failure")
                        for r in comparison_rows)
    missed = sum(_boolean(r["missed_repair"], "missed_repair") for r in comparison_rows)
    accepted = sum(r["checker_decision"] == "KEEP" for r in comparison_rows)
    rejected = sum(r["checker_decision"] == "REJECT" for r in comparison_rows)
    return {
        "mode": mode,
        "split": "tracking_shuffled_objects:dev" if mode == "live" else "synthetic_demo",
        "screened_questions": len(screen_rows),
        "baseline_errors_found": sum(
            not _boolean(r["baseline_correct"], "baseline_correct")
            and not _boolean(r["baseline_parse_failure"], "baseline_parse_failure")
            for r in screen_rows
        ),
        "baseline_parse_failures_in_screen": sum(_boolean(r["baseline_parse_failure"], "baseline_parse_failure")
                                                 for r in screen_rows),
        "selected_baseline_wrong_questions": evaluated,
        "desired_baseline_wrong_questions": desired,
        "max_screen": max_screen,
        "enough_baseline_errors_found": evaluated >= desired,
        "checker": {"kept": accepted, "rejected": rejected, "indeterminate": indeterminate},
        "correct_on_selected_subset": {
            "no_skills": 0,
            "forced_skill": repairs,
            "applicability_selected": selected_repairs,
        },
        "conditional_accuracy_on_selected_subset": {
            "no_skills": 0.0 if evaluated else None,
            "forced_skill": repairs / evaluated if evaluated else None,
            "applicability_selected": selected_repairs / evaluated if evaluated else None,
        },
        "forced_skill_repairs": repairs,
        "checker_kept_repairs": selected_repairs,
        "checker_rejected_but_forced_repaired": missed,
        "checker_rejected_and_forced_stayed_wrong": sum(
            r["checker_decision"] == "REJECT" and not _boolean(r["forced_correct"], "forced_correct")
            for r in comparison_rows
        ),
        "forced_solver_parse_failures": sum(_boolean(r["forced_parse_failure"], "forced_parse_failure")
                                            for r in comparison_rows),
        "warning": (
            "These examples were intentionally selected because the no-skills model was wrong. "
            "Conditional accuracy is not representative accuracy on the full dev/test set. "
            "No negative-transfer rate can be estimated on this subset because it contains "
            "no baseline-correct cases. A repaired answer does not prove the skill caused "
            "the change; these are a tiny DEV pilot, not held-out or statistically significant results."
        ),
    }


def _save_all(output, screen_rows, comparison_rows, summary):
    _write_csv(output / "screen.csv", screen_rows, SCREEN_FIELDS)
    _write_csv(output / "comparisons.csv", comparison_rows, COMPARE_FIELDS)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _demo_data():
    skill = {
        "skill_id": "skill_006", "name": SKILL_NAME,
        "description": "Infer initial fixed positions from positional constraints.",
        "applies_when": "Problems with fixed positional clues",
        "does_not_apply_when": "Swap tracking tasks",
    }
    examples = [
        {"id": f"demo:{i}", "config": ("three_objects", "five_objects", "seven_objects")[i % 3],
         "input": f"DEMO_Q{i}: What is the final answer?", "target": "(A)"}
        for i in range(8)
    ]

    def fake_solver(prompt):
        num = next(i for i in range(8) if f"DEMO_Q{i}:" in prompt)
        forced = "Learned reasoning skills:" in prompt
        wrong_baseline = num in (1, 2, 4, 6)
        correct = (not wrong_baseline) if not forced else (num in (0, 1, 3, 4, 5, 7))
        return "FINAL ANSWER: (A)" if correct else "FINAL ANSWER: (B)"

    def fake_judge(prompt):
        accepted = "DEMO_Q4:" in prompt
        return json.dumps({"applicable": accepted, "reason": "Synthetic control, not Gemini."})

    return examples, skill, fake_solver, fake_judge


def _load_live():
    from src.dataset import load_split
    from src.skill_library import SkillLibrary
    from src.llm import DEFAULT_MODEL, get_llm
    return load_split, SkillLibrary, DEFAULT_MODEL, get_llm


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="Offline deterministic demonstration")
    group.add_argument("--live", action="store_true", help="Run Gemini on BBH development examples")
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--n-wrong", type=int, default=3,
                        help="Target number of baseline-incorrect DEV questions (default 3)")
    parser.add_argument("--max-screen", type=int, default=20,
                        help="Maximum number of dev examples to screen (default 20)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.n_wrong < 1 or args.max_screen < args.n_wrong:
        parser.error("Require 1 <= --n-wrong <= --max-screen")
    if args.max_screen > 50 and args.live:
        parser.error("The saved TSO development split contains only 50 examples; use --max-screen <= 50")

    if args.demo:
        examples, skill, solver, judge = _demo_data()
        mode, model = "demo", "deterministic_fake_llm"
    else:
        load_split, SkillLibrary, model, get_llm = _load_live()
        if not args.library.is_file():
            parser.error(f"Library not found: {args.library}")
        skills = SkillLibrary.load(args.library).skills
        matches = [s for s in skills if s.get("name", "").casefold() == SKILL_NAME.casefold()]
        if len(matches) != 1:
            parser.error(f"Expected exactly one skill named {SKILL_NAME!r}; found {len(matches)}.")
        skill = matches[0]
        examples = balanced_dev_order(load_split("tracking_shuffled_objects", "dev"))
        solver = judge = get_llm()  # SAME configured model, different role-specific prompts.
        mode = "live"

    if len(examples) < args.max_screen and args.live:
        parser.error(f"There are only {len(examples)} dev examples.")
    output = args.output_dir / mode
    try:
        validate_skill(skill)
    except ValueError as exc:
        parser.error(str(exc))
    manifest = manifest_for(examples, skill, model_name=model, mode=mode)
    try:
        saved_screen, saved_comparisons = _load_checkpoint(output, manifest)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"\n{'REAL GEMINI' if args.live else 'SYNTHETIC DEMO'}: BASELINE-WRONG DEV PILOT", flush=True)
    print(f"Finding up to {args.n_wrong} baseline-incorrect questions "
          f"(screen at most {args.max_screen}).", flush=True)

    def save_screen(rows):
        _write_csv(output / "screen.csv", rows, SCREEN_FIELDS)

    screen, wrong, screened_count = screen_for_errors(
        examples, solver, n_wrong=args.n_wrong, max_screen=args.max_screen,
        cached=saved_screen, on_screen=save_screen,
    )
    screen = screen[:screened_count]
    if not wrong:
        summary = summarize(screen, [], desired=args.n_wrong, max_screen=args.max_screen, mode=mode)
        _save_all(output, screen, [], summary)
        print("No baseline-incorrect development questions found in this screening budget.", flush=True)
        print("Saved:", output / "summary.json", flush=True)
        return 0

    def save_comparison(rows):
        # We only save completed pairs. If an API call fails mid-pair, baseline
        # screens stay cached; rerunning retries that pair only.
        _write_csv(output / "comparisons.csv", rows, COMPARE_FIELDS)

    comparisons = compare_baseline_errors(
        wrong, skill, solver, judge, cached=saved_comparisons,
        on_comparison=save_comparison,
    )
    summary = summarize(screen, comparisons, desired=args.n_wrong,
                        max_screen=args.max_screen, mode=mode)
    _save_all(output, screen, comparisons, summary)
    print("\nRESULTS (selected baseline-wrong development questions only):", flush=True)
    print(f"  Screened: {screened_count}; selected baseline-wrong: {len(comparisons)}", flush=True)
    print(f"  Forced skill repaired: {summary['forced_skill_repairs']}/{len(comparisons)}", flush=True)
    print(f"  Checker-selected repaired: {summary['checker_kept_repairs']}/{len(comparisons)}", flush=True)
    print(f"  Checker rejected skills that repaired a baseline error: "
          f"{summary['checker_rejected_but_forced_repaired']}", flush=True)
    print(f"  Judge parsing failures: {summary['checker']['indeterminate']}", flush=True)
    if not summary["enough_baseline_errors_found"]:
        print("  NOTE: Fewer baseline errors found than requested; "
              "you can raise --max-screen and rerun to resume.", flush=True)
    print("Screen CSV:", output / "screen.csv", flush=True)
    print("Comparison CSV:", output / "comparisons.csv", flush=True)
    print("Summary JSON:", output / "summary.json", flush=True)
    print("NOTE: Selected DEV diagnostic, NOT overall accuracy or a significance test.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
