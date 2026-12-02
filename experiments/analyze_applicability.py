"""Audit which retrieved reasoning skills the applicability checker keeps.

Two ways to run from the repository root:

    # No API key, model, or BBH download needed. Synthetic smoke test only.
    python experiments/analyze_applicability.py --demo

    # Actual BBH *development* questions with an evolved skill library.
    python experiments/analyze_applicability.py --live \
        --library path/to/nonempty_skill_library.json \
        --n 5 --top-k 3 --retriever tfidf

Use --retriever embedding to use a sentence-transformer retrieval model instead
of the inexpensive lexical TF-IDF diagnostic. The live mode uses the Gemini API
and should be run only when API access is configured.

Outputs per-question/skill decisions to CSV and summary counts to JSON.
This is a SELECTION audit, not an accuracy or negative-transfer evaluation:
acceptance/rejection alone cannot show whether a chosen skill improved solving.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.applicability import select_applicable_skills_with_details
from src.retrieval import make_scorer, retrieve
from src.skill_library import SkillLibrary


CSV_COLUMNS = (
    "question_id",
    "config",
    "skill_id",
    "skill_name",
    "retrieval_score",
    "applicable",
    "reason",
)


def example_config(example):
    """Return the three/five/seven-object config from the saved BBH record."""
    if "config" in example:
        return example["config"]
    # A readable label for synthetic examples, which are not BBH examples.
    return "synthetic"


def choose_balanced_dev_examples(examples, n):
    """Choose a reproducible mix of 3/5/7-object questions for small audits.

    load_split() returns examples grouped by configuration. Taking [:n]
    would otherwise select only three-object questions for small n.
    """
    buckets = {}
    for example in examples:
        buckets.setdefault(example["config"], []).append(example)

    preferred = ("three_objects", "five_objects", "seven_objects")
    keys = [name for name in preferred if name in buckets]
    keys += sorted(name for name in buckets if name not in preferred)
    positions = {name: 0 for name in keys}
    chosen = []

    while len(chosen) < n:
        added = False
        for name in keys:
            pos = positions[name]
            if pos < len(buckets[name]) and len(chosen) < n:
                chosen.append(buckets[name][pos])
                positions[name] += 1
                added = True
        if not added:
            break
    return chosen


def audit_examples(examples, skills, llm, *, top_k=3, retriever="tfidf"):
    """Audit candidate-selection decisions; never uses gold target answers.

    Returns (rows, summary). The caller is responsible for saving the outputs.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not skills:
        raise ValueError("Skill library is empty: supply an evolved library.")

    scorer = make_scorer(retriever, skills)
    rows = []
    questions_with_no_selected_skills = 0
    counts_by_config = {}

    for example in examples:
        question = example["input"]
        question_id = example["id"]
        config = example_config(example)
        if config not in counts_by_config:
            counts_by_config[config] = {"questions": 0, "candidates": 0, "kept": 0, "rejected": 0}
        stats = counts_by_config[config]
        stats["questions"] += 1

        candidates = retrieve(question, skills, k=top_k, scorer=scorer)
        detail = select_applicable_skills_with_details(
            question=question, skills=candidates, llm=llm,
        )
        if not detail["applicable_skills"]:
            questions_with_no_selected_skills += 1

        for decision in detail["decisions"]:
            accepted = bool(decision["applicable"])
            stats["candidates"] += 1
            stats["kept" if accepted else "rejected"] += 1
            rows.append({
                "question_id": question_id,
                "config": config,
                "skill_id": decision["skill_id"],
                "skill_name": decision["skill_name"],
                "retrieval_score": decision["retrieval_score"],
                "applicable": accepted,
                "reason": decision["reason"],
            })

    kept = sum(bool(r["applicable"]) for r in rows)
    questions = len(examples)
    total = len(rows)
    summary = {
        "questions_evaluated": questions,
        "candidate_decisions": total,
        "skills_kept": kept,
        "skills_rejected": total - kept,
        "acceptance_rate": kept / total if total else 0.0,
        "avg_skills_kept_per_question": kept / questions if questions else 0.0,
        "questions_with_no_selected_skills": questions_with_no_selected_skills,
        "retriever": retriever,
        "top_k": top_k,
        "by_config": counts_by_config,
        "note": (
            "These counts describe checker selections only; they do NOT "
            "measure solver accuracy, precision of applicability judgments, "
            "or negative transfer."
        ),
    }
    return rows, summary


def save_audit(rows, summary, output_dir):
    """Write inspectable results without changing source data or models."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "decisions.csv"
    summary_path = output_dir / "summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return csv_path, summary_path


def make_demo():
    """Tiny synthetic smoke test, NOT data for the final research report."""
    skills = [
        {
            "skill_id": "demo_swap",
            "name": "Track Swaps",
            "description": "Update ownership after every exchange, one step at a time.",
            "applies_when": "Objects change owners through swaps.",
            "does_not_apply_when": "There is a fixed ordering and no swaps.",
        },
        {
            "skill_id": "demo_order",
            "name": "Constraint Ordering",
            "description": "Combine fixed before/after constraints into an ordering.",
            "applies_when": "Positions are fixed and described by ordering clues.",
            "does_not_apply_when": "Objects exchange owners over time.",
        },
    ]
    examples = [
        {"id": "demo:swap", "input": "After two swaps, who owns the red ball?"},
        {"id": "demo:order", "input": "In a fixed line, who stands before Ava?"},
    ]

    def fake_llm(prompt):
        """Deterministic illustrative labels, not actual model predictions."""
        swap_question = "After two swaps" in prompt
        swap_skill = "Name: Track Swaps" in prompt
        order_question = "In a fixed line" in prompt
        order_skill = "Name: Constraint Ordering" in prompt
        accepted = (swap_question and swap_skill) or (order_question and order_skill)
        return json.dumps({
            "applicable": accepted,
            "reason": "Synthetic demo decision; no LLM was used.",
        })

    return examples, skills, fake_llm


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Synthetic, offline smoke test")
    mode.add_argument("--live", action="store_true", help="Run on real BBH development examples using Gemini")
    parser.add_argument(
        "--library", type=Path, default=ROOT / "skills" / "skill_library.json",
        help="JSON file containing evolved skill dictionaries (live mode)",
    )
    parser.add_argument("--n", type=int, default=5, help="Maximum BBH development questions (live mode; 1-50)")
    parser.add_argument("--top-k", type=int, default=3, help="Skills checked for each question")
    parser.add_argument(
        "--retriever", choices=("tfidf", "embedding"), default="tfidf",
        help="TF-IDF for a lightweight audit; embedding for semantic retrieval",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "applicability_audit",
        help="Location for decisions.csv and summary.json",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.top_k < 1:
        raise SystemExit("--top-k must be at least 1")

    if args.demo:
        examples, skills, llm = make_demo()
        mode_name = "SYNTHETIC DEMO (not project results)"
    else:
        if not 1 <= args.n <= 50:
            raise SystemExit("--n must be between 1 and 50 for the held-out development split")
        # The repository currently ships an empty skill_library.json placeholder.
        # Real experiments require an actual evolved skill library.
        if not args.library.is_file():
            raise SystemExit(f"Skill library file not found: {args.library}")
        library = SkillLibrary.load(args.library)
        skills = library.skills
        if not skills:
            raise SystemExit(
                f"The skill library is empty: {args.library}\n"
                "Supply an evolved library via --library. No API calls were made."
            )

        # Import only in live mode: --demo needs no BBH files or API packages.
        from src.dataset import load_split
        from src.llm import get_llm

        examples = choose_balanced_dev_examples(
            load_split("tracking_shuffled_objects", "dev"), args.n
        )
        llm = get_llm()
        mode_name = "LIVE BBH DEVELOPMENT (not final test)"

    rows, summary = audit_examples(
        examples, skills, llm, top_k=args.top_k, retriever=args.retriever,
    )
    summary["mode"] = mode_name
    if args.live:
        summary["library_file"] = str(args.library)
        summary["dataset_split"] = "tracking_shuffled_objects:dev"
    out = args.output_dir / ("demo" if args.demo else "dev")
    csv_path, summary_path = save_audit(rows, summary, out)

    print("\n" + mode_name)
    print(f"Questions: {summary['questions_evaluated']}")
    print(f"Candidates checked: {summary['candidate_decisions']}")
    print(f"Skills kept: {summary['skills_kept']}")
    print(f"Skills rejected: {summary['skills_rejected']}")
    print(f"Acceptance rate: {summary['acceptance_rate']:.1%}")
    print(f"Decisions CSV: {csv_path}")
    print(f"Summary JSON: {summary_path}")
    print("NOTE: Acceptance rate is NOT solver accuracy or negative transfer rate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
