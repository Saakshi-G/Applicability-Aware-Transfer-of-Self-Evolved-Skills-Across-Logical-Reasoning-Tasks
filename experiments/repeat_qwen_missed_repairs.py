"""Repeat two suspected missed-positive-transfer examples on the BBH DEV split.

For the existing `applicability-check` branch. Requires the earlier file
`experiments/compare_qwen_baseline_errors.py` and its dependencies.

Run from the project root:

    python experiments/repeat_qwen_missed_repairs.py --demo

    # First, faithfully repeat the previous deterministic Qwen settings.
    python experiments/repeat_qwen_missed_repairs.py --live --seeds 0,1,2,3,4

    # Optional: a separate, exploratory sampling-sensitivity check.
    python experiments/repeat_qwen_missed_repairs.py --live \
      --seeds 0,1,2,3,4 --temperature 0.3 \
      --output-dir results/qwen_missed_repair_sampling

Only the two *already identified* baseline-wrong, forced-skill-repaired
questions are used, verified against the prior saved comparisons.csv and the
existing BBH DEV split. The saved checker REJECT verdicts and explanations
are reused: no new Gemini calls are made. Qwen solves each question twice,
with and without the exact same learned skill. Its responses are saved for
manual inspection. Results are checkpointed and configuration fingerprinted.

IMPORTANT: These examples were *selected because the pilot showed a repair*.
This is a repeatability diagnostic, NOT an unbiased accuracy study. At
temperature=0 Ollama may give identical outputs for every seed. A different
temperature is a different experimental condition, not a literal rerun of
the original pilot; even varying seeds is not a significance test.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import compare_baseline_errors as earlier
from experiments import compare_qwen_baseline_errors as qwen
from src.baseline import SOLVE_PROMPT_PATH, build_prompt, extract_answer, is_correct

ORIGINAL_PILOT = ROOT / "results" / "baseline_error_pilot_qwen" / "live" / "comparisons.csv"
DEFAULT_LIBRARY = ROOT / "skills" / "library_ungated_qwen3b_final.json"
DEFAULT_OUTPUT = ROOT / "results" / "qwen_missed_repair_repeat"
REPAIRED_IDS = (
    "tracking_shuffled_objects_three_objects:1",
    "tracking_shuffled_objects_five_objects:23",
)
CSV_FIELDS = (
    "question_id", "config", "seed", "temperature", "gold_answer",
    "original_baseline_prediction", "original_forced_prediction", "checker_decision",
    "checker_reason", "no_skills_prediction", "no_skills_correct",
    "forced_prediction", "forced_correct", "no_skills_parse_failure",
    "forced_parse_failure", "effect", "reproduced_original_repair",
    "no_skills_response_path", "forced_response_path",
)


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def parse_bool(value, field):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"Invalid {field}: {value!r}")


def parse_seeds(value):
    try:
        parts = [part.strip() for part in str(value).split(",")]
        if not parts or any(not re.fullmatch(r"\d+", p) for p in parts):
            raise ValueError
        seeds = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValueError("--seeds must be comma-separated nonnegative integers, e.g. 0,1,2") from exc
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seeds cannot contain duplicate values")
    if len(seeds) > 50:
        raise ValueError("Limit to at most 50 seeds per diagnostic run")
    return seeds


def read_original_repairs(path, wanted_ids=REPAIRED_IDS):
    """Verify BOTH question IDs were genuine missed repairs in the saved pilot."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(
            f"Saved Qwen pilot not found: {path}\n"
            "First complete compare_qwen_baseline_errors.py --live."
        )
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "question_id", "gold_answer", "skill_id", "skill_name",
            "baseline_prediction", "baseline_correct", "forced_prediction",
            "forced_correct", "checker_decision", "checker_reason",
            "checker_parse_failure", "missed_repair", "forced_parse_failure",
        }
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Pilot CSV missing required columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)

    wanted = set(wanted_ids)
    if len(wanted_ids) != len(wanted):
        raise ValueError("Duplicate requested question ID")
    selected = {}
    for row in rows:
        qid = row["question_id"]
        if qid not in wanted:
            continue
        if qid in selected:
            raise ValueError(f"Repeated question ID in pilot CSV: {qid}")
        if row["skill_name"] != earlier.SKILL_NAME:
            raise ValueError(f"Wrong pilot skill for {qid}: {row['skill_name']}")
        if row["checker_decision"] != "REJECT" or parse_bool(row["checker_parse_failure"], "checker_parse_failure"):
            raise ValueError(f"Prior checker did not give a valid REJECT for {qid}")
        if not (parse_bool(row["missed_repair"], "missed_repair")
                and not parse_bool(row["baseline_correct"], "baseline_correct")
                and parse_bool(row["forced_correct"], "forced_correct")
                and not parse_bool(row["forced_parse_failure"], "forced_parse_failure")):
            raise ValueError(f"Prior experiment did not establish a missed repair for {qid}")
        if row["baseline_prediction"] in ("", "UNPARSEABLE"):
            raise ValueError(f"Original baseline wasn't parseable for {qid}")
        selected[qid] = row
    if set(selected) != wanted:
        raise ValueError(f"Missing requested repaired IDs from pilot: {sorted(wanted - set(selected))}")
    return selected


def prepare_cases(examples, skill, pilot_rows, wanted_ids=REPAIRED_IDS):
    """Verify dataset split, skill identity and gold targets before model calls."""
    earlier.validate_skill(skill)
    by_id = {}
    for example in examples:
        if example["id"] in by_id:
            raise ValueError(f"Duplicate BBH example ID: {example['id']}")
        by_id[example["id"]] = example
    cases = []
    for qid in wanted_ids:
        if qid not in by_id:
            raise ValueError(f"Question {qid} isn't in the saved Tracking Shuffled Objects DEV split")
        if qid not in pilot_rows:
            raise ValueError(f"Question {qid} wasn't a verified prior repair")
        example, prior = by_id[qid], pilot_rows[qid]
        if prior["gold_answer"] != example["target"]:
            raise ValueError(f"Gold answer mismatch for {qid}")
        if prior["skill_id"] != str(skill["skill_id"]):
            raise ValueError(f"Skill ID mismatch for {qid}; don't change the skill library")
        cases.append({"example": example, "prior": prior})
    return cases


def effect_of(plain_prediction, forced_prediction, gold):
    if plain_prediction is None or forced_prediction is None:
        return "unparseable"
    plain_good, forced_good = is_correct(plain_prediction, gold), is_correct(forced_prediction, gold)
    if not plain_good and forced_good:
        return "repaired"
    if plain_good and not forced_good:
        return "broken"
    return "unchanged_correct" if plain_good else "unchanged_wrong"


def summary_for(rows, cases, seeds, temperature, mode):
    clean = [r for r in rows if r["effect"] != "unparseable"]
    effect_counts = Counter(r["effect"] for r in rows)
    question_summary = {}
    for case in cases:
        qid = case["example"]["id"]
        subset = [r for r in rows if r["question_id"] == qid]
        valid = [r for r in subset if r["effect"] != "unparseable"]
        question_summary[qid] = {
            "trials": len(subset),
            "valid_answer_pairs": len(valid),
            "baseline_correct": sum(parse_bool(r["no_skills_correct"], "no_skills_correct") for r in valid),
            "forced_correct": sum(parse_bool(r["forced_correct"], "forced_correct") for r in valid),
            "repaired": sum(r["effect"] == "repaired" for r in valid),
            "broken": sum(r["effect"] == "broken" for r in valid),
            "unchanged_wrong": sum(r["effect"] == "unchanged_wrong" for r in valid),
            "unchanged_correct": sum(r["effect"] == "unchanged_correct" for r in valid),
            "unparseable": len(subset) - len(valid),
        }
    return {
        "mode": mode,
        "split": "tracking_shuffled_objects:dev" if mode == "live" else "synthetic_demo",
        "question_ids": [c["example"]["id"] for c in cases],
        "skill": earlier.SKILL_NAME,
        "checker": "REJECT (reused from prior Qwen + Gemini pilot; not rejudged)",
        "seeds": list(seeds),
        "temperature": temperature,
        "expected_paired_trials": len(cases) * len(seeds),
        "completed_paired_trials": len(rows),
        "valid_answer_pairs": len(clean),
        "effect_counts": {key: effect_counts[key] for key in
                          ("repaired", "broken", "unchanged_correct", "unchanged_wrong", "unparseable")},
        "original_repairs_reproduced": effect_counts["repaired"],
        "per_question": question_summary,
        "caveat": (
            "These two DEV questions were selected AFTER a pilot showed that a rejected skill repaired them. "
            "This repeatability check is not an unbiased estimate of positive transfer or solver accuracy. "
            "Qwen via Ollama is generally quantized and differs from the team's SOL model. "
            "At temperature=0, seeds may yield identical outputs; repeated identical results are not "
            "statistically independent evidence. Changes under nonzero temperature can reflect sampling "
            "variation. The saved applicability judge decisions were not rerun."
        ),
    }


def manifest_for(cases, skill, *, model_identity, seeds, temperature, max_new_tokens, mode):
    return {
        "mode": mode,
        "model_identity": model_identity,
        "seeds": list(seeds),
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "skill_sha256": _hash(json.dumps(skill, ensure_ascii=False, sort_keys=True)),
        "solve_prompt_sha256": _hash(SOLVE_PROMPT_PATH.read_text(encoding="utf-8")),
        "cases": [{
            "id": c["example"]["id"],
            "input_sha256": _hash(c["example"]["input"]),
            "target": c["example"]["target"],
            "prior_checker_reason": c["prior"]["checker_reason"],
            "prior_baseline": c["prior"]["baseline_prediction"],
            "prior_forced": c["prior"]["forced_prediction"],
        } for c in cases],
    }


def _atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _read_checkpoint(output, manifest):
    manifest_path = output / "manifest.json"
    path = output / "trials.csv"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                f"Saved results in {output} use different settings, skill, or questions. "
                "Pass a NEW --output-dir for a different run."
            )
    elif path.exists() or (output / "summary.json").exists():
        raise ValueError(f"Saved results exist without manifest in {output}")
    else:
        _atomic_json(manifest_path, manifest)

    rows = earlier._read_csv(path, CSV_FIELDS)
    eligible = {(c["id"], str(s)) for c in manifest["cases"] for s in manifest["seeds"]}
    seen = set()
    for row in rows:
        key = (row["question_id"], row["seed"])
        if key in seen or key not in eligible:
            raise ValueError(f"Duplicate or unexpected saved trial: {key}")
        seen.add(key)
        if float(row["temperature"]) != manifest["temperature"]:
            raise ValueError(f"Mismatched checkpoint temperature for {key}")
        for column in ("no_skills_correct", "forced_correct", "no_skills_parse_failure",
                       "forced_parse_failure", "reproduced_original_repair"):
            parse_bool(row[column], column)
    return rows


def _response_filename(qid, seed, condition):
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", qid)
    return f"responses/{safe}_seed{seed}_{condition}.txt"


def run_trials(cases, skill, *, seeds, temperature, solver_factory, output, model_identity,
               max_new_tokens=1536, mode="live"):
    """Run matched no-skill/forced-skill pairs; checkpoint after each pair."""
    output = Path(output)
    manifest = manifest_for(
        cases, skill, model_identity=model_identity, seeds=seeds,
        temperature=temperature, max_new_tokens=max_new_tokens, mode=mode,
    )
    rows = _read_checkpoint(output, manifest)
    saved = {(r["question_id"], int(r["seed"])) for r in rows}
    total = len(cases) * len(seeds)
    for seed in seeds:
        solver = solver_factory(seed)
        for case in cases:
            ex, prior = case["example"], case["prior"]
            key = (ex["id"], seed)
            if key in saved:
                print(f"[cached] {ex['id']} seed={seed}", flush=True)
                continue
            plain_prompt = build_prompt(ex["input"], skills=[])
            forced_prompt = build_prompt(ex["input"], skills=[skill])
            if plain_prompt == forced_prompt:
                raise ValueError("The learned skill did not change the solving prompt")
            raw_plain = solver(plain_prompt)
            raw_forced = solver(forced_prompt)
            pred_plain = extract_answer(raw_plain)
            pred_forced = extract_answer(raw_forced)
            gold = ex["target"]
            effect = effect_of(pred_plain, pred_forced, gold)
            base_path = _response_filename(ex["id"], seed, "baseline")
            forced_path = _response_filename(ex["id"], seed, "forced")
            for relative, raw in ((base_path, raw_plain), (forced_path, raw_forced)):
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(raw, encoding="utf-8")
            row = {
                "question_id": ex["id"],
                "config": ex.get("config", "unknown"),
                "seed": seed,
                "temperature": temperature,
                "gold_answer": gold,
                "original_baseline_prediction": prior["baseline_prediction"],
                "original_forced_prediction": prior["forced_prediction"],
                "checker_decision": prior["checker_decision"],
                "checker_reason": prior["checker_reason"],
                "no_skills_prediction": pred_plain or "UNPARSEABLE",
                "no_skills_correct": is_correct(pred_plain, gold),
                "forced_prediction": pred_forced or "UNPARSEABLE",
                "forced_correct": is_correct(pred_forced, gold),
                "no_skills_parse_failure": pred_plain is None,
                "forced_parse_failure": pred_forced is None,
                "effect": effect,
                "reproduced_original_repair": effect == "repaired",
                "no_skills_response_path": base_path,
                "forced_response_path": forced_path,
            }
            rows.append(row)
            saved.add(key)
            earlier._write_csv(output / "trials.csv", rows, CSV_FIELDS)
            _atomic_json(output / "summary.json", summary_for(rows, cases, seeds, temperature, mode))
            print(f"[{len(rows)}/{total}] {ex['id']} seed={seed}: "
                  f"plain={pred_plain or 'UNPARSEABLE'} "
                  f"({'correct' if row['no_skills_correct'] else 'wrong'}), "
                  f"forced={pred_forced or 'UNPARSEABLE'} "
                  f"({'correct' if row['forced_correct'] else 'wrong'}), "
                  f"effect={effect}", flush=True)
    result = summary_for(rows, cases, seeds, temperature, mode)
    _atomic_json(output / "summary.json", result)
    return result


def make_solver(*, model, endpoint, temperature, max_new_tokens, timeout, seed):
    """Match original Qwen solver exactly at temperature=0; vary only requested options."""
    if temperature == 0:
        return qwen.make_ollama_solver(
            model=model, endpoint=endpoint, seed=seed,
            max_new_tokens=max_new_tokens, timeout=timeout,
        )
    url = endpoint.rstrip("/") + "/api/generate"

    def solver(prompt):
        response = qwen._json_request(
            url,
            payload={
                "model": model, "prompt": str(prompt), "stream": False,
                "options": {"temperature": temperature, "seed": seed,
                            "num_predict": max_new_tokens},
            },
            timeout=timeout,
        ).get("response")
        if not isinstance(response, str):
            raise RuntimeError("Ollama didn't return a text 'response'")
        return response.strip()

    return solver


def demo_data():
    skill = {"skill_id": "skill_006", "name": earlier.SKILL_NAME,
             "description": "Set initial positions before other operations."}
    examples = [
        {"id": "demo:1", "input": "DEMO_A: What is the answer?", "target": "(A)", "config": "three_objects"},
        {"id": "demo:2", "input": "DEMO_B: What is the answer?", "target": "(A)", "config": "five_objects"},
    ]
    priors = [
        {"baseline_prediction": "(B)", "forced_prediction": "(A)",
         "checker_decision": "REJECT", "checker_reason": "Synthetic checker: reject",},
        {"baseline_prediction": "(B)", "forced_prediction": "(A)",
         "checker_decision": "REJECT", "checker_reason": "Synthetic checker: reject",},
    ]
    return [{"example": ex, "prior": prior} for ex, prior in zip(examples, priors)], skill


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="Offline deterministic fake-model demonstration")
    group.add_argument("--live", action="store_true", help="Local Ollama Qwen rerun on real BBH dev questions")
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--pilot-comparisons", type=Path, default=ORIGINAL_PILOT)
    parser.add_argument("--model", default=qwen.DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=qwen.DEFAULT_ENDPOINT)
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated seeds, default 0,1,2,3,4")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds)
        if not (0 <= args.temperature <= 2):
            raise ValueError("--temperature must be between 0 and 2")
        if args.max_new_tokens < 1 or args.timeout <= 0:
            raise ValueError("max_new_tokens and timeout must be positive")
        if not args.ollama_url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("For safety, --ollama-url must refer to localhost")
        if args.demo:
            cases, skill = demo_data()
            def fake_factory(seed):
                def fake(prompt):
                    has_skill = "Learned reasoning skills:" in prompt
                    if "DEMO_A:" in prompt:
                        ans = "A" if has_skill else "B"
                    else:
                        ans = "A" if (seed == 0 and has_skill) else "B"
                    return f"SYNTHETIC RESPONSE. FINAL ANSWER: ({ans})"
                return fake
            mode, identity, factory = "demo", "synthetic_fake_qwen", fake_factory
            output = args.output_dir / "demo"
        else:
            from src.dataset import load_split
            from src.skill_library import SkillLibrary
            pilot = read_original_repairs(args.pilot_comparisons)
            if not args.library.is_file():
                raise ValueError(f"Skill library not found: {args.library}")
            library = SkillLibrary.load(args.library).skills
            matches = [s for s in library if s.get("name", "").casefold() == earlier.SKILL_NAME.casefold()]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {earlier.SKILL_NAME!r} skill, got {len(matches)}")
            skill = matches[0]
            cases = prepare_cases(load_split("tracking_shuffled_objects", "dev"), skill, pilot)
            digest = qwen.available_model_digest(endpoint=args.ollama_url, model=args.model)
            identity = f"ollama:{args.model}:digest={digest}:endpoint={args.ollama_url}"
            def factory(seed):
                return make_solver(
                    model=args.model, endpoint=args.ollama_url, temperature=args.temperature,
                    max_new_tokens=args.max_new_tokens, timeout=args.timeout, seed=seed,
                )
            mode, output = "live", args.output_dir / "live"
        print(f"\n{('REAL QWEN' if mode == 'live' else 'OFFLINE DEMO')}: REPEAT TWO MISSED REPAIRS", flush=True)
        print(f"Question IDs: {', '.join(c['example']['id'] for c in cases)}", flush=True)
        print(f"Seeds: {','.join(map(str, seeds))}; temperature: {args.temperature}", flush=True)
        print("Checker: reuse prior Gemini REJECT reasons; no new Gemini API calls", flush=True)
        summary = run_trials(
            cases, skill, seeds=seeds, temperature=args.temperature,
            solver_factory=factory, output=output, model_identity=identity,
            max_new_tokens=args.max_new_tokens, mode=mode,
        )
        print("\nRESULTS (selected DEV questions; not a test-set estimate):", flush=True)
        print(f"Completed pairs: {summary['completed_paired_trials']}/{summary['expected_paired_trials']}", flush=True)
        print("Replicated original wrong->correct effect:", summary["original_repairs_reproduced"], flush=True)
        for qid, val in summary["per_question"].items():
            print(f"  {qid}: repaired={val['repaired']}, broken={val['broken']}, "
                  f"unchanged_correct={val['unchanged_correct']}, "
                  f"unchanged_wrong={val['unchanged_wrong']}, "
                  f"unparseable={val['unparseable']}", flush=True)
        print("Trial CSV:", output / "trials.csv", flush=True)
        print("Full model responses:", output / "responses", flush=True)
        print("Summary JSON:", output / "summary.json", flush=True)
        print("NOTE: Temperature=0 may give identical responses across seeds; "
              "this is an exploratory repeatability check, not proof of effect.", flush=True)
        return 0
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
