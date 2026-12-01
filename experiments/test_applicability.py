
from pathlib import Path
import sys

# Allow imports from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.dataset import load_bbh_task
from src.skill_library import SkillLibrary
from src.retrieval import make_scorer, retrieve
from src.applicability import select_applicable_skills
from src.llm import get_llm


TASK = "tracking_shuffled_objects_five_objects"
NUM_EXAMPLES = 1
TOP_K = 3


def main():

    # 1. Load target questions.
    examples = load_bbh_task(TASK)
    examples = examples[:NUM_EXAMPLES]

    # 2. Load the learned skill library.
    library_path = PROJECT_ROOT / "skills" / "skill_library.json"
    library = SkillLibrary.load(library_path)

    skills = library.skills

    if not skills:
        print("The skill library is empty.")
        print("Run skill evolution first to generate skills.")
        return

    print(f"Loaded {len(skills)} skills.")

    # 3. Create the retrieval scorer.
    scorer = make_scorer("tfidf", skills)

    # 4. Initialize the LLM.
    llm = get_llm()

    # 5. Retrieve and check skills for each question.
    for i, example in enumerate(examples, start=1):

        question = example["input"]

        print("\n" + "=" * 60)
        print(f"Example {i}")
        print("=" * 60)

        print("\nTarget question:")
        print(question)

        # Retrieve candidate skills.
        retrieved_skills = retrieve(
            question=question,
            skills=skills,
            k=TOP_K,
            scorer=scorer,
        )

        print(f"\nRetrieved {len(retrieved_skills)} candidate skills.")

        # Check whether the retrieved skills are applicable.
        selected_skills = select_applicable_skills(
            question=question,
            skills=retrieved_skills,
            llm=llm,
        )

        print("\nFinal applicable skills:")

        if selected_skills:
            for skill in selected_skills:
                print(f"- {skill['name']}")
        else:
            print("No applicable skills selected.")


if __name__ == "__main__":
    main()
