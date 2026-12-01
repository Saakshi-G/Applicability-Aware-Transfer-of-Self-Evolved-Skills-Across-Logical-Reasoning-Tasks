
"""
applicability-aware skill selection.

gets candidate skills from src.retrieval.retrieve(), checks whether
each skill is appropriate for the target question, and returns only
the applicable skills.

retrieval function returns:
    [(skill_dict, similarity_score), ...]

this module returns:
    [skill_dict, skill_dict, ...]

the returned skill dictionaries can be passed directly to
src.baseline.build_prompt().
"""

import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = PROJECT_ROOT / "prompts" / "applicability_check.txt"


DEFAULT_PROMPT = """
You are an applicability analyst for learned reasoning skills.

Your task is to determine whether a candidate reasoning skill is
appropriate for solving a new target question.

Do not judge applicability based only on similar words or objects.
Evaluate whether the skill's actual reasoning procedure can help solve
the target question.

Consider:
1. What reasoning does the target question require?
2. What procedure does the skill recommend?
3. Are the skill's assumptions valid for this question?
4. Could applying the skill help, or could it mislead the solver?

A skill may be applicable even if it does not solve the entire question.
It must provide a useful and compatible reasoning strategy.

Reject the skill if its procedure is unrelated, its assumptions are
invalid, or applying it would likely cause incorrect reasoning.

Return ONLY a JSON object in this format:

{
    "applicable": true,
    "reason": "Brief explanation."
}

Use false if the skill is not applicable.

=== TARGET QUESTION ===
{question}

=== CANDIDATE SKILL ===
Name: {skill_name}

Description:
{skill_description}

Applicable when:
{applies_when}

Not applicable when:
{does_not_apply_when}

=== DECISION ===
"""


def _load_prompt():
    """load project prompt, or use the default."""

    if PROMPT_PATH.exists():
        prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()

        if prompt:
            return prompt

    return DEFAULT_PROMPT


def _format_prompt(question, skill):
    """fill the prompt placeholders without str.format()."""

    prompt = _load_prompt()

    values = {
        "{question}": str(question),
        "{skill_name}": str(skill.get("name", "")),
        "{skill_description}": str(skill.get("description", "")),
        "{applies_when}": str(skill.get("applies_when", "")),
        "{does_not_apply_when}": str(
            skill.get("does_not_apply_when", "")
        ),
    }

    for placeholder, value in values.items():
        prompt = prompt.replace(placeholder, value)

    return prompt


def _parse_response(response):
    """
    Parse the llm's json decision.

    returns:
        {"applicable": bool, "reason": str}

    invalid responses default to rejection.
    """

    if not response:
        return {
            "applicable": False,
            "reason": "Empty LLM response.",
        }

    response = str(response).strip()

    # attempt to parse the whole response
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        data = None

    # extract json if other info
    if not isinstance(data, dict):
        response = re.sub(
            r"```(?:json)?",
            "",
            response,
            flags=re.IGNORECASE,
        ).strip()

        match = re.search(r"\{.*\}", response, flags=re.DOTALL)

        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, dict):
        return {
            "applicable": False,
            "reason": "Could not parse applicability decision.",
        }

    decision = data.get("applicable")

    # only take a bool
    if not isinstance(decision, bool):
        return {
            "applicable": False,
            "reason": "Invalid applicability value.",
        }

    reason = data.get("reason", "")

    return {
        "applicable": decision,
        "reason": str(reason).strip(),
    }


def check_applicability(question, skill, llm=None):
    """
    check one skill against one target question.

    params:
        question: target question string.
        skill: skill dictionary.
        llm: optional callable that accepts a prompt and returns text.

    returns:
        dictionary containing the skill ID, name, decision, and reason.
    """

    if not isinstance(skill, dict):
        return {
            "skill_id": "unknown",
            "skill_name": "Unknown skill",
            "applicable": False,
            "reason": "Skill is not a dictionary.",
        }

    skill_id = skill.get("skill_id", "unknown")
    skill_name = skill.get("name", "Unnamed skill")

    if not skill.get("name") or not skill.get("description"):
        return {
            "skill_id": skill_id,
            "skill_name": skill_name,
            "applicable": False,
            "reason": "Skill is missing its name or description.",
        }

    # use llm wrapper
    if llm is None:
        from src.llm import get_llm
        llm = get_llm()

    prompt = _format_prompt(question, skill)
    response = llm(prompt)
    decision = _parse_response(response)

    return {
        "skill_id": skill_id,
        "skill_name": skill_name,
        "applicable": decision["applicable"],
        "reason": decision["reason"],
    }


def _unpack_retrieved_item(item):
    """
    support both retrieval formats:

        (skill_dict, score)   <- src.retrieval.retrieve()
        skill_dict           <- plain skill list

    returns:
        skill_dict, score
    """

    if isinstance(item, tuple) and len(item) == 2:
        skill, score = item
        return skill, score

    return item, None


def select_applicable_skills(question, skills, llm=None):
    """
    check retrieved candidates and return applicable skill dictionaries.

    input:
        skills = [(skill_dict, similarity_score), ...]

    output:
        [skill_dict, ...]

    this output is compatible with baseline.build_prompt().
    """

    if not skills:
        return []

    selected_skills = []

    for item in skills:
        skill, score = _unpack_retrieved_item(item)

        result = check_applicability(
            question=question,
            skill=skill,
            llm=llm,
        )

        status = "KEEP" if result["applicable"] else "REJECT"

        if score is not None:
            print(
                f"[Applicability] {result['skill_name']} "
                f"(retrieval score: {score:.3f}): {status}"
            )
        else:
            print(
                f"[Applicability] {result['skill_name']}: {status}"
            )

        if result["reason"]:
            print(f"  Reason: {result['reason']}")

        if result["applicable"]:
            selected_skills.append(skill)

    return selected_skills


def select_applicable_skills_with_details(
    question,
    skills,
    llm=None,
):
    """
    detailed version for debugging and analysis.

    returns:
        {
            "applicable_skills": [...],
            "decisions": [...]
        }

    each decision includes the retrieval score when available.
    """

    selected_skills = []
    decisions = []

    for item in skills or []:
        skill, score = _unpack_retrieved_item(item)

        result = check_applicability(
            question=question,
            skill=skill,
            llm=llm,
        )

        result["retrieval_score"] = score
        decisions.append(result)

        if result["applicable"]:
            selected_skills.append(skill)

    return {
        "applicable_skills": selected_skills,
        "decisions": decisions,
    }
