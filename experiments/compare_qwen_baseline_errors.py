"""Qwen2.5-3B baseline-error pilot + Gemini applicability judge (BBH DEV only).

Put this file in experiments/ on the existing applicability-check branch. Requires
its sibling experiments/compare_baseline_errors.py from the earlier pilot.

On your Mac, install Ollama and pull qwen2.5:3b-instruct before --smoke-test or
--live. The Ollama model is locally quantized (Q4_K_M by default); it is the
Qwen2.5-3B-Instruct *model family*, NOT the unquantized Hugging Face checkpoint
used in the team's SOL/GPU experiments. Do not pool its numerical results with
those experiments.

Commands (run from the project root):
    python experiments/compare_qwen_baseline_errors.py --demo
    python experiments/compare_qwen_baseline_errors.py --smoke-test
    python experiments/compare_qwen_baseline_errors.py --live \
        --library skills/library_ungated_qwen3b_final.json \
        --n-wrong 3 --max-screen 20

In live mode:
  - Qwen runs locally via Ollama for baseline AND forced-skill solving;
  - existing src.llm.get_llm uses Gemini ONLY to judge skill applicability;
  - no gold answer enters prompts;
  - only the saved Tracking Shuffled Objects dev split is used;
  - completed screening and comparisons are checkpointed for resuming;
  - results are stored separately from the earlier Gemini/Gemini pilot.

No changes to your teammate's files or to your earlier experiments are needed.
"""

import argparse
import json
import sys
from pathlib import Path
from urllib import error, request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import compare_baseline_errors as previous
from src.baseline import build_prompt, extract_answer, is_correct

DEFAULT_LIBRARY = ROOT / "skills" / "library_ungated_qwen3b_final.json"
DEFAULT_OUTPUT = ROOT / "results" / "baseline_error_pilot_qwen"
DEFAULT_MODEL = "qwen2.5:3b-instruct"
DEFAULT_ENDPOINT = "http://127.0.0.1:11434"


def _json_request(url, *, payload=None, timeout=60):
    """Request JSON from a local Ollama HTTP endpoint, with useful errors."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except (error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Could not reach local Ollama. Install/open Ollama on your Mac, "
            "then run: ollama pull qwen2.5:3b-instruct\n"
            f"Endpoint: {url}. Original error: {exc}"
        ) from exc
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError(f"Ollama returned invalid JSON from {url}: {exc}") from exc
    if not isinstance(result, dict):
        raise RuntimeError(f"Expected JSON object from Ollama, received: {type(result).__name__}")
    if result.get("error"):
        raise RuntimeError(f"Ollama error: {result['error']}")
    return result


def available_model_digest(*, endpoint=DEFAULT_ENDPOINT, model=DEFAULT_MODEL):
    """Check exact local tag and return immutable digest for run provenance."""
    data = _json_request(endpoint.rstrip("/") + "/api/tags")
    for entry in data.get("models", []):
        if entry.get("name") == model or entry.get("model") == model:
            return entry.get("digest") or "digest-unavailable"
    raise RuntimeError(
        f"Ollama model {model!r} isn't installed locally. "
        f"Run: ollama pull {model}"
    )


def make_ollama_solver(*, endpoint=DEFAULT_ENDPOINT, model=DEFAULT_MODEL,
                       max_new_tokens=1536, timeout=300, seed=0):
    """Return prompt -> Qwen response; uses Ollama's Qwen chat template."""
    if max_new_tokens < 1 or timeout <= 0:
        raise ValueError("max_new_tokens and timeout must be positive")
    url = endpoint.rstrip("/") + "/api/generate"

    def solver(prompt):
        data = _json_request(
            url,
            payload={
                "model": model,
                "prompt": str(prompt),
                "stream": False,
                "options": {"temperature": 0, "seed": seed,
                            "num_predict": max_new_tokens},
            },
            timeout=timeout,
        )
        response = data.get("response")
        if not isinstance(response, str):
            raise RuntimeError("Ollama didn't return a text 'response'.")
        return response.strip()

    solver.description = (
        f"ollama:{model}:temperature=0:seed={seed}:num_predict={max_new_tokens}"
    )
    return solver


def _real_examples_and_skill(library):
    from src.dataset import load_split
    from src.skill_library import SkillLibrary

    if not library.is_file():
        raise ValueError(f"Skill library not found: {library}")
    skills = SkillLibrary.load(library).skills
    matches = [skill for skill in skills
               if skill.get("name", "").casefold() == previous.SKILL_NAME.casefold()]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {previous.SKILL_NAME!r} skill in {library}; got {len(matches)}."
        )
    examples = previous.balanced_dev_order(load_split("tracking_shuffled_objects", "dev"))
    previous.validate_skill(matches[0])
    return examples, matches[0]


def run_pilot(*, examples, skill, solver, judge, mode, output_dir,
              n_wrong, max_screen, model_identity, judge_identity):
    """Reuse the earlier tested checkpoint/screen/compare machinery verbatim."""
    if max_screen > len(examples):
        raise ValueError(f"Only {len(examples)} dev questions available, got max_screen={max_screen}")
    output = Path(output_dir) / mode
    previous.validate_skill(skill)
    manifest = previous.manifest_for(
        examples, skill,
        model_name=f"solver={model_identity}; judge={judge_identity}", mode=mode,
    )
    saved_screen, saved_comparisons = previous._load_checkpoint(output, manifest)

    print(f"\n{('REAL QWEN + GEMINI' if mode == 'live' else 'OFFLINE DEMO')}: "
          "BASELINE-WRONG DEV PILOT", flush=True)
    print(f"Solver: {model_identity}", flush=True)
    print(f"Judge: {judge_identity}", flush=True)
    print(f"Find up to {n_wrong} baseline errors in at most {max_screen} questions.", flush=True)

    screen, wrong, seen = previous.screen_for_errors(
        examples, solver, n_wrong=n_wrong, max_screen=max_screen,
        cached=saved_screen,
        on_screen=lambda rows: previous._write_csv(
            output / "screen.csv", rows, previous.SCREEN_FIELDS
        ),
    )
    screen = screen[:seen]
    comparisons = previous.compare_baseline_errors(
        wrong, skill, solver, judge,
        cached=saved_comparisons,
        on_comparison=lambda rows: previous._write_csv(
            output / "comparisons.csv", rows, previous.COMPARE_FIELDS
        ),
    ) if wrong else []
    summary = previous.summarize(
        screen, comparisons, desired=n_wrong, max_screen=max_screen, mode=mode
    )
    summary.update({
        "solver": model_identity,
        "applicability_judge": judge_identity,
        "solver_note": (
            "Local Ollama Qwen2.5-3B-Instruct is quantized by default. "
            "Do NOT compare its accuracy directly with the team's unquantized "
            "Hugging Face model results on SOL."
            if mode == "live" else "Offline fake models; NOT real results."
        ),
    })
    previous._save_all(output, screen, comparisons, summary)

    print("\nRESULTS (development data; not held-out test):", flush=True)
    print(f"Screened: {seen}; baseline errors found: {summary['baseline_errors_found']}; "
          f"answer parse failures: {summary['baseline_parse_failures_in_screen']}", flush=True)
    print(f"Baseline-wrong comparisons: {len(comparisons)}", flush=True)
    print(f"Forced skill repairs: {summary['forced_skill_repairs']}", flush=True)
    print(f"Checker-rejected but forced-skill repaired: "
          f"{summary['checker_rejected_but_forced_repaired']}", flush=True)
    print(f"Judge indeterminate: {summary['checker']['indeterminate']}", flush=True)
    print(f"Screen CSV: {output / 'screen.csv'}", flush=True)
    print(f"Comparisons CSV: {output / 'comparisons.csv'}", flush=True)
    print(f"Summary JSON: {output / 'summary.json'}", flush=True)
    if not summary["enough_baseline_errors_found"]:
        print("You can increase --max-screen and rerun to resume from checkpoints.", flush=True)
    print("NOTE: Selected DEV pilot, not representative accuracy or a significance test.", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="Offline fake model tests; no Ollama or Gemini")
    group.add_argument("--smoke-test", action="store_true", help="Run one BBH dev question through local Qwen; no Gemini")
    group.add_argument("--live", action="store_true", help="Qwen via Ollama + Gemini applicability check")
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_ENDPOINT,
                        help="Local Ollama base URL, default http://127.0.0.1:11434")
    parser.add_argument("--judge-model", default=None,
                        help="Gemini model override; by default use the one configured in .env")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--n-wrong", type=int, default=3)
    parser.add_argument("--max-screen", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if args.n_wrong < 1 or args.max_screen < args.n_wrong:
        parser.error("Require 1 <= --n-wrong <= --max-screen")
    if args.max_new_tokens < 1 or args.timeout <= 0:
        parser.error("--max-new-tokens and --timeout must be positive")
    if args.live and args.max_screen > 50:
        parser.error("Only 50 questions in the saved TSO dev split; use --max-screen <= 50")
    if not args.ollama_url.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("For safety, --ollama-url must point to localhost.")

    if args.demo:
        examples, skill, solver, judge = previous._demo_data()
        run_pilot(
            examples=examples, skill=skill, solver=solver, judge=judge,
            mode="demo", output_dir=args.output_dir,
            n_wrong=min(args.n_wrong, 4), max_screen=min(args.max_screen, len(examples)),
            model_identity="deterministic_fake_qwen", judge_identity="deterministic_fake_judge",
        )
        return 0

    try:
        digest = available_model_digest(endpoint=args.ollama_url, model=args.model)
        solver = make_ollama_solver(
            endpoint=args.ollama_url, model=args.model,
            max_new_tokens=args.max_new_tokens, timeout=args.timeout,
        )
        examples, skill = _real_examples_and_skill(args.library)
        solver_identity = f"{solver.description}:digest={digest}"
        if args.smoke_test:
            example = examples[0]
            raw = solver(build_prompt(example["input"], skills=[]))
            answer = extract_answer(raw)
            print("Qwen smoke test on one real BBH DEV question:")
            print("Question ID:", example["id"])
            print("Parsed answer:", answer or "UNPARSEABLE")
            print("Gold answer:", example["target"])
            print("Correct:", is_correct(answer, example["target"]))
            if answer is None:
                print("Last 400 response characters:", repr(raw[-400:]))
                print("If output was truncated, try --max-new-tokens 2048")
            return 0

        from src.llm import DEFAULT_MODEL as GEMINI_DEFAULT, get_llm
        judge_model = args.judge_model or GEMINI_DEFAULT
        judge = get_llm(model_name=judge_model)
        run_pilot(
            examples=examples, skill=skill, solver=solver, judge=judge,
            mode="live", output_dir=args.output_dir,
            n_wrong=args.n_wrong, max_screen=args.max_screen,
            model_identity=solver_identity,
            judge_identity=f"gemini:{judge_model}",
        )
        return 0
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
