"""Tests for the JSON-based applicability-check branch.

Run from repository root:
    python -m pytest tests/test_applicability.py -v

All LLM calls are simulated. No Gemini API key or BBH download is needed.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.applicability import (
    _format_prompt,
    _parse_response,
    check_applicability,
    select_applicable_skills,
    select_applicable_skills_with_details,
)
from experiments.analyze_applicability import (
    audit_examples, choose_balanced_dev_examples, make_demo, save_audit,
)


SKILL_SWAP = {
    "skill_id": "s1",
    "name": "Track Swaps",
    "description": "Update the owner of each object after every swap.",
    "applies_when": "The task describes swaps or sequential exchanges.",
    "does_not_apply_when": "The task only describes a fixed ordering.",
}
SKILL_ORDER = {
    "skill_id": "s2",
    "name": "Order Constraints",
    "description": "Combine before/after relationships into a fixed sequence.",
    "applies_when": "The positions are fixed by clues.",
    "does_not_apply_when": "Positions change through swaps.",
}
QUESTION = "Alice gives Bob a red ball, then Bob swaps it with Chris. Who owns it?"


def judge(accepted, reason="Test decision"):
    """Fake LLM with same callable interface as src.llm.get_llm()."""
    def llm(_prompt):
        return json.dumps({"applicable": accepted, "reason": reason})
    return llm


def test_parse_plain_true_and_false():
    assert _parse_response('{"applicable": true, "reason": "Fits."}') == {
        "applicable": True, "reason": "Fits."
    }
    assert _parse_response('{"applicable": false, "reason": "No match."}') == {
        "applicable": False, "reason": "No match."
    }


def test_parse_fenced_json_and_preamble():
    response = 'Result:\n```json\n{"applicable": true, "reason": "Useful."}\n```'
    assert _parse_response(response) == {"applicable": True, "reason": "Useful."}


def test_parse_invalid_json_defaults_to_reject():
    result = _parse_response('{"applicable": true, invalid}')
    assert result["applicable"] is False
    assert "parse" in result["reason"].lower()


def test_parse_empty_response_defaults_to_reject():
    assert _parse_response(None)["applicable"] is False
    assert _parse_response("")["applicable"] is False
    assert _parse_response("   ")["applicable"] is False


def test_parse_requires_boolean_not_string_or_number():
    for bad_value in ('"true"', '"false"', '1', '0', 'null'):
        output = _parse_response('{"applicable": ' + bad_value + '}')
        assert output["applicable"] is False
        assert "invalid" in output["reason"].lower()


def test_parse_missing_decision_defaults_to_reject():
    output = _parse_response('{"reason": "Cannot decide"}')
    assert output["applicable"] is False


def test_parse_non_object_defaults_to_reject():
    assert _parse_response("[true, false]")["applicable"] is False
    assert _parse_response("no valid response")["applicable"] is False


def test_parse_reason_is_normalized_to_string():
    output = _parse_response('{"applicable": true, "reason": 123}')
    assert output == {"applicable": True, "reason": "123"}


def test_format_prompt_includes_procedure_and_both_conditions():
    output = _format_prompt("Which object is where?", SKILL_SWAP)
    for text in (
        "Which object is where?",
        SKILL_SWAP["name"],
        SKILL_SWAP["description"],
        SKILL_SWAP["applies_when"],
        SKILL_SWAP["does_not_apply_when"],
    ):
        assert text in output
    assert "{skill_description}" not in output
    assert "{question}" not in output


def test_format_prompt_preserves_curly_braces_in_question():
    question = "Object {red} swaps with object {blue}."
    assert question in _format_prompt(question, SKILL_SWAP)


def test_check_applicability_keeps_approved_skill():
    result = check_applicability(QUESTION, SKILL_SWAP, llm=judge(True, "Tracks exchanges."))
    assert result == {
        "skill_id": "s1", "skill_name": "Track Swaps",
        "applicable": True, "reason": "Tracks exchanges.",
    }


def test_check_applicability_rejects_inapplicable_skill():
    result = check_applicability(QUESTION, SKILL_ORDER, llm=judge(False, "Fixed ordering only."))
    assert result["applicable"] is False
    assert result["reason"] == "Fixed ordering only."


def test_invalid_skill_never_calls_llm():
    def must_not_call(_prompt):
        raise AssertionError("LLM must not be called")
    result = check_applicability(QUESTION, "not a dictionary", llm=must_not_call)
    assert result["applicable"] is False
    assert result["skill_id"] == "unknown"


def test_missing_required_skill_information_never_calls_llm():
    def must_not_call(_prompt):
        raise AssertionError("LLM must not be called")
    for skill in ({"skill_id": "s3", "name": "Missing description"},
                  {"skill_id": "s4", "description": "Missing name"}):
        result = check_applicability(QUESTION, skill, llm=must_not_call)
        assert result["applicable"] is False
        assert "missing" in result["reason"].lower()


def test_checker_sends_question_and_skill_to_llm():
    seen = []
    def fake_llm(prompt):
        seen.append(prompt)
        return '{"applicable": true, "reason": "OK"}'
    check_applicability(QUESTION, SKILL_SWAP, llm=fake_llm)
    assert len(seen) == 1
    assert QUESTION in seen[0]
    assert SKILL_SWAP["description"] in seen[0]


def test_empty_candidate_list_avoids_model_call():
    def must_not_call(_prompt):
        raise AssertionError("LLM must not be called")
    assert select_applicable_skills(QUESTION, [], llm=must_not_call) == []
    assert select_applicable_skills_with_details(QUESTION, [], llm=must_not_call) == {
        "applicable_skills": [], "decisions": [],
    }


def test_select_handles_plain_skill_dictionaries_and_keeps_order(capsys):
    # Both skills are accepted, so returned skill order should match input order.
    result = select_applicable_skills(QUESTION, [SKILL_ORDER, SKILL_SWAP], llm=judge(True))
    capsys.readouterr()
    assert [s["skill_id"] for s in result] == ["s2", "s1"]


def test_select_handles_retrieval_tuples_and_rejects_one(capsys):
    responses = iter([
        '{"applicable": false, "reason": "Wrong procedure."}',
        '{"applicable": true, "reason": "Helpful."}',
    ])
    def fake_llm(_prompt):
        return next(responses)
    candidates = [(SKILL_ORDER, 0.92), (SKILL_SWAP, 0.67)]
    result = select_applicable_skills(QUESTION, candidates, llm=fake_llm)
    output = capsys.readouterr().out
    assert result == [SKILL_SWAP]
    assert "0.920" in output and "0.670" in output
    assert "REJECT" in output and "KEEP" in output


def test_detailed_selection_preserves_scores_reasons_and_input_skills():
    original = [dict(SKILL_SWAP), dict(SKILL_ORDER)]
    responses = iter([judge(True), judge(False)])
    result = select_applicable_skills_with_details(
        QUESTION,
        [(original[0], 0.71), (original[1], 0.24)],
        llm=lambda prompt: next(responses)(prompt),
    )
    assert result["applicable_skills"] == [original[0]]
    assert result["decisions"][0]["retrieval_score"] == 0.71
    assert result["decisions"][1]["retrieval_score"] == 0.24
    assert result["decisions"][1]["applicable"] is False
    assert original == [SKILL_SWAP, SKILL_ORDER]  # no in-place changes


def test_demo_audit_counts_are_correct():
    examples, skills, fake_llm = make_demo()
    rows, summary = audit_examples(examples, skills, fake_llm, top_k=2)
    assert len(rows) == 4  # 2 questions x 2 candidate skills
    assert summary["questions_evaluated"] == 2
    assert summary["candidate_decisions"] == 4
    assert summary["skills_kept"] == 2
    assert summary["skills_rejected"] == 2
    assert summary["acceptance_rate"] == 0.5
    assert summary["avg_skills_kept_per_question"] == 1
    assert summary["questions_with_no_selected_skills"] == 0
    assert summary["by_config"]["synthetic"]["kept"] == 2


def test_audit_rejects_invalid_k_and_empty_library():
    examples, skills, fake_llm = make_demo()
    for invalid in (0, -1):
        try:
            audit_examples(examples, skills, fake_llm, top_k=invalid)
        except ValueError as error:
            assert "top_k" in str(error)
        else:
            raise AssertionError("Expected ValueError")
    try:
        audit_examples(examples, [], fake_llm, top_k=1)
    except ValueError as error:
        assert "empty" in str(error).lower()
    else:
        raise AssertionError("Expected ValueError")


def test_audit_output_csv_and_json(tmp_path):
    examples, skills, fake_llm = make_demo()
    rows, summary = audit_examples(examples, skills, fake_llm, top_k=2)
    csv_path, json_path = save_audit(rows, summary, tmp_path)
    import csv
    with csv_path.open(newline="", encoding="utf-8") as handle:
        saved_rows = list(csv.DictReader(handle))
    assert len(saved_rows) == 4
    assert {r["applicable"] for r in saved_rows} == {"True", "False"}
    assert json.loads(json_path.read_text(encoding="utf-8"))["skills_kept"] == 2


def test_balanced_dev_sample_covers_all_three_difficulties():
    grouped = [
        {"id": f"{kind}:{i}", "config": kind, "input": "example"}
        for kind in ("three_objects", "five_objects", "seven_objects")
        for i in range(3)
    ]
    chosen = choose_balanced_dev_examples(grouped, 5)
    assert [row["config"] for row in chosen] == [
        "three_objects", "five_objects", "seven_objects",
        "three_objects", "five_objects",
    ]
    assert len({row["id"] for row in chosen}) == 5
