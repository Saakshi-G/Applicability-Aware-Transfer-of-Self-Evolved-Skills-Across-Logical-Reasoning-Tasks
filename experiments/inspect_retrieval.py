"""Inspect cross-encoder skill rankings without running the solver.

Example:
  python experiments/inspect_retrieval.py \
      --library skills/library_ungated_qwen3b_final.json \
      --family tracking_shuffled_objects --split dev --device cpu
"""
from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_split
from src.retrieval import (
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    CrossEncoderScorer,
    EmbeddingScorer,
    rank_skills,
)
from src.skill_library import SkillLibrary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--family", default="tracking_shuffled_objects",
                        choices=["tracking_shuffled_objects", "logical_deduction"])
    parser.add_argument("--split", default="dev",
                        choices=["dev", "validation", "evolution", "test"])
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cross-encoder-model", default=DEFAULT_CROSS_ENCODER_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    skills = SkillLibrary.load(args.library).skills
    if not skills:
        parser.error(f"{args.library} has no skills")
    examples = load_split(args.family, args.split)
    if args.limit is not None:
        examples = examples[:args.limit]
    if not examples:
        parser.error("selected split has no questions")

    cross_encoder = CrossEncoderScorer(
        skills,
        model_name=args.cross_encoder_model,
        device=args.device,
        batch_size=args.batch_size,
    )
    minilm = EmbeddingScorer(
        skills,
        model_name=args.embedding_model,
        embedding_backend="sentence_transformers",
    )

    top1_matches = 0
    topk_overlap = 0.0
    print(f"Cross-encoder: {args.cross_encoder_model} ({args.device})")
    print(f"MiniLM bi-encoder: {args.embedding_model}")
    for example in examples:
        cross_ranked = rank_skills(example["input"], skills, cross_encoder)
        minilm_ranked = rank_skills(example["input"], skills, minilm)
        cross_ids = [index for index, _ in cross_ranked[:args.k]]
        minilm_ids = [index for index, _ in minilm_ranked[:args.k]]
        top1_matches += cross_ids[:1] == minilm_ids[:1]
        topk_overlap += len(set(cross_ids) & set(minilm_ids)) / max(1, args.k)

        def display(ranked):
            return ", ".join(
                f"{skills[index]['skill_id']} ({score:.3f})"
                for index, score in ranked[:args.k]
            )

        print(f"{example['id']}\n  cross-encoder: {display(cross_ranked)}\n  MiniLM:        {display(minilm_ranked)}")

    count = len(examples)
    print(f"\nTop-1 agreement: {top1_matches}/{count} ({top1_matches / count:.1%})")
    print(f"Mean top-{args.k} set overlap: {topk_overlap / count:.3f} ({topk_overlap / count:.1%})")


if __name__ == "__main__":
    main()