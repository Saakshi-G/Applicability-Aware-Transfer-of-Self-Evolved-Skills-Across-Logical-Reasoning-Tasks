"""
Similarity retrieval: pick the k library skills most similar to a question.

Similarity is TF-IDF cosine over skill text (name + description +
applies_when) and the question text. It uses no model and no extra packages,
so it is fast, deterministic and easy to explain. It is lexical, not truly
semantic: a question with no words in common with any skill scores 0 for every
skill, and ties are broken by library order.

`EmbeddingScorer` is the semantic version: cosine similarity between sentence
embeddings (default model sentence-transformers/all-MiniLM-L6-v2). Select the
hand-built `hf_mean_pool` or configured `sentence_transformers` encoder with
`make_scorer`. Any object with .scores(question) -> list of floats, one per
skill, also works as a scorer. `CrossEncoderScorer` compares each question and
skill together and can rerank the full (small) library.
"""
import math
from collections import Counter

from src.skill_library import _STOPWORDS, _words


def retrieval_text(skill):
    return " ".join(skill.get(f, "") for f in ("name", "description", "applies_when"))


def _tokens(text):
    return [w for w in _words(text) if w not in _STOPWORDS]


class TfidfScorer:

    def __init__(self, skills):
        docs = [Counter(_tokens(retrieval_text(s))) for s in skills]
        n = len(docs)
        df = Counter(w for d in docs for w in d)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}
        self.unseen_idf = math.log(1 + n) + 1.0      # words no skill uses
        self.vectors = [self._vector(d) for d in docs]

    def _vector(self, counts):
        vec = {w: (1 + math.log(c)) * self.idf.get(w, self.unseen_idf)
               for w, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in vec.values()))
        return vec, norm

    def scores(self, question):
        q_vec, q_norm = self._vector(Counter(_tokens(question)))
        out = []
        for d_vec, d_norm in self.vectors:
            if q_norm == 0 or d_norm == 0:
                out.append(0.0)
                continue
            dot = sum(x * d_vec[w] for w, x in q_vec.items() if w in d_vec)
            out.append(dot / (q_norm * d_norm))
        return out


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-TinyBERT-L-2-v2"


def hf_embed_fn(model_name=DEFAULT_EMBEDDING_MODEL, batch_size=32):
    """texts -> list of unit-length vectors (mean-pooled transformer states)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    def embed(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                            max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.extend(torch.nn.functional.normalize(vec, dim=-1).cpu().tolist())
        return out

    return embed


def sentence_transformer_embed_fn(model_name=DEFAULT_EMBEDDING_MODEL, batch_size=32):
    """texts -> vectors using the model's configured Sentence Transformers pooling."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts):
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    return embed


class EmbeddingScorer:
    """Cosine similarity between sentence embeddings of the question and each skill.

    `embed_fn(list[str]) -> list[list[float]]` is injectable so tests need no
    model. By default it loads `model_name` on first use.
    """

    def __init__(self, skills, model_name=DEFAULT_EMBEDDING_MODEL, embed_fn=None,
                 embedding_backend="hf_mean_pool"):
        if embed_fn is not None:
            self.embed = embed_fn
        elif embedding_backend == "hf_mean_pool":
            self.embed = hf_embed_fn(model_name)
        elif embedding_backend == "sentence_transformers":
            self.embed = sentence_transformer_embed_fn(model_name)
        else:
            raise ValueError(
                f"unknown embedding backend '{embedding_backend}' "
                "(use 'hf_mean_pool' or 'sentence_transformers')"
            )
        self.skill_vectors = [_unit(v) for v in self.embed([retrieval_text(s) for s in skills])]
        self._cache = {}

    def scores(self, question):
        if question not in self._cache:
            self._cache[question] = _unit(self.embed([question])[0])
        q = self._cache[question]
        return [sum(a * b for a, b in zip(q, v)) for v in self.skill_vectors]


def cross_encoder_skill_text(skill):
    fields = (
        ("Procedure", "description"),
        ("Use when", "applies_when"),
        ("Avoid when", "does_not_apply_when"),
    )
    parts = [f"Skill: {skill.get('name', '')}"]
    parts.extend(f"{label}: {skill.get(key, '')}" for label, key in fields if skill.get(key))
    return "\n".join(parts)


class CrossEncoderScorer:
    """Score each question-skill pair jointly with a cross-encoder."""

    def __init__(self, skills, model_name=DEFAULT_CROSS_ENCODER_MODEL,
                 device=None, batch_size=32, model=None):
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device=device)
        self.model = model
        self.skill_texts = [cross_encoder_skill_text(skill) for skill in skills]
        self.batch_size = batch_size
        self._cache = {}

    def scores(self, question):
        if question not in self._cache:
            pairs = [(question, skill_text) for skill_text in self.skill_texts]
            raw_scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            if hasattr(raw_scores, "tolist"):
                raw_scores = raw_scores.tolist()
            scores = []
            for score in raw_scores:
                if isinstance(score, (list, tuple)):
                    if len(score) != 1:
                        raise ValueError("cross-encoder must return one relevance score per pair")
                    score = score[0]
                score = float(score)
                if not math.isfinite(score):
                    raise ValueError("cross-encoder returned a non-finite relevance score")
                scores.append(score)
            if len(scores) != len(self.skill_texts):
                raise ValueError("cross-encoder returned a different number of scores than input pairs")
            self._cache[question] = scores
        return list(self._cache[question])


def _unit(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else list(vec)


def make_scorer(kind, skills, model_name=DEFAULT_EMBEDDING_MODEL, embed_fn=None,
                embedding_backend="hf_mean_pool",
                cross_encoder_model=DEFAULT_CROSS_ENCODER_MODEL,
                cross_encoder_device=None, cross_encoder_batch_size=32,
                cross_encoder=None):
    """Build a lexical, bi-encoder, or question-skill cross-encoder scorer."""
    if kind == "tfidf":
        return TfidfScorer(skills)
    if kind == "embedding":
        return EmbeddingScorer(
            skills,
            model_name=model_name,
            embed_fn=embed_fn,
            embedding_backend=embedding_backend,
        )
    if kind == "cross_encoder":
        return CrossEncoderScorer(
            skills,
            model_name=cross_encoder_model,
            device=cross_encoder_device,
            batch_size=cross_encoder_batch_size,
            model=cross_encoder,
        )
    raise ValueError(
        f"unknown retriever '{kind}' "
        "(use 'tfidf', 'embedding', or 'cross_encoder')"
    )


def rank_skills(question, skills, scorer=None):
    """All skill indices, best first, with their scores: [(index, score), ...]."""
    scorer = scorer or TfidfScorer(skills)
    scores = scorer.scores(question)
    order = sorted(range(len(skills)), key=lambda i: (-scores[i], i))
    return [(i, scores[i]) for i in order]


def retrieve(question, skills, k, scorer=None):
    """Top-k skills for the question: [(skill, score), ...]."""
    return [(skills[i], s) for i, s in rank_skills(question, skills, scorer)[:k]]
