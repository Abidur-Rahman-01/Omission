"""AMBER generative metrics (CHAIR, Cover, Hal, Cog), ported line for line from AMBER's inference.py
(github.com/junyangwang0410/AMBER, data files in data/amber/), per response, so they can be bootstrapped.

score(text, gt) returns the per-response counts that AMBER sums:
  hall  = sum(safe_flag_list)   (CHAIR numerator; hallucinated object nouns)
  nouns = len(safe_flag_list)   (CHAIR denominator)
  cover = covered truth objects, truth = number of truth objects
  cog   = covered 'hallu' objects, cog_n = number of 'hallu' objects
mentioned(text) gives the vocabulary words a text mentions exactly (word or one of its associated words), used
for routing and for the candidate set; the evaluation itself always uses score().
"""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/amber"
SIMILARITY = 0.8
warnings.filterwarnings("ignore", category=UserWarning)

_association = json.loads((DATA / "relation.json").read_text(encoding="utf-8"))
_hallucination_words = []
for _w1 in _association:
    _hallucination_words.append(_w1)
    _hallucination_words.extend(_association[_w1])
_hallucination_set = set(_hallucination_words)
_global_safe = [l.split("\n")[0] for l in (DATA / "safe_words.txt").read_text(encoding="utf-8").splitlines(keepends=True)]
_annotations = json.loads((DATA / "annotations.json").read_text(encoding="utf-8"))
_nlp = None


def ground_truth(amber_id: int) -> dict:
    return _annotations[amber_id - 1]


def _spacy():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_lg")
    return _nlp


_matrix = None


def _similarity_matrix():
    """spaCy Doc.similarity for every pair of association words, computed once (same vectors, same cosine)."""
    global _matrix
    if _matrix is None:
        import numpy as np
        nlp = _spacy()
        words = sorted(_hallucination_set)
        docs = [nlp(w) for w in words]
        V = np.stack([d.vector for d in docs]).astype(np.float32)
        norms = np.array([d.vector_norm for d in docs], np.float32)
        safe = np.where(norms > 0, norms, 1)
        S = (V @ V.T) / np.outer(safe, safe)
        S[(norms == 0)[:, None] | (norms == 0)[None, :]] = 0.0
        np.fill_diagonal(S, 1.0)  # spaCy returns 1.0 for identical single-token texts, vector or not
        _matrix = ({w: k for k, w in enumerate(words)}, S > SIMILARITY, np.abs(S - SIMILARITY) < 1e-4)
    return _matrix


@lru_cache(maxsize=None)
def _similar_spacy(word1: str, word2: str) -> bool:
    nlp = _spacy()
    return nlp(word1).similarity(nlp(word2)) > SIMILARITY


def _similar(word1: str, word2: str) -> bool:
    index, above, near = _similarity_matrix()
    if word1 in index and word2 in index and not near[index[word1], index[word2]]:
        return bool(above[index[word1], index[word2]])
    return _similar_spacy(word1, word2)


@lru_cache(maxsize=200000)
def _nouns(text: str) -> tuple:
    import nltk
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
    tagged = nltk.pos_tag(nltk.word_tokenize(text))
    return tuple(lemmatizer.lemmatize(w) for w, pos in tagged if pos.startswith("NN"))


def mentioned(text: str) -> set:
    nouns = [n for n in _nouns(text) if n in _hallucination_set]
    out = set()
    for w, related in _association.items():
        if w in nouns or any(r in nouns for r in related):
            out.add(w)
    return out


def score(text: str, gt: dict) -> dict:
    nouns = [n for n in _nouns(text) if n in _hallucination_set]
    safe_words, safe_list = [], []
    for idx, word in enumerate(gt["truth"]):
        safe_words += _association[word]
        safe_list += [idx] * len(_association[word])
    ha_words, ha_list = [], []
    for idx, word in enumerate(gt["hallu"]):
        ha_words += _association[word]
        ha_list += [idx] * len(_association[word])
    safe_words += gt["truth"]
    safe_len = len(gt["truth"])
    safe_list += [0] * safe_len
    safe_flag_list = [0] * len(nouns)
    ha_words += gt["hallu"]
    ha_len = len(gt["hallu"])
    ha_list += [0] * ha_len
    for idx, noun in enumerate(nouns):
        if noun in _global_safe:
            continue
        if noun in safe_words:
            for j in range(len(safe_words)):
                if noun == safe_words[j]:
                    if j < (len(safe_list) - safe_len):
                        safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                    else:
                        safe_list[j] = 1
                    break
            continue
        if noun in ha_words:
            for j in range(len(ha_words)):
                if noun == ha_words[j]:
                    if j < (len(ha_list) - ha_len):
                        ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                    else:
                        ha_list[j] = 1
                    break
        for j, check_word in enumerate(ha_words):
            if _similar(noun, check_word):
                if j < (len(ha_list) - ha_len):
                    ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                else:
                    ha_list[j] = 1
                break
        flag = False
        for j, check_word in enumerate(safe_words):
            if _similar(noun, check_word):
                flag = True
                if j < (len(safe_list) - safe_len):
                    safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                else:
                    safe_list[j] = 1
                break
        if flag:
            continue
        safe_flag_list[idx] = 1
    covered = frozenset(k for k, v in enumerate(safe_list[-safe_len:]) if v) if safe_len else frozenset()
    return {"hall": sum(safe_flag_list), "nouns": len(safe_flag_list), "cover": len(covered), "covered": covered,
            "truth": safe_len, "cog": sum(ha_list[-ha_len:]) if ha_len else 0, "cog_n": ha_len}


def aggregate(scores: list[dict]) -> dict:
    """AMBER's corpus-level numbers (the 0.001 initialisers of metrics.txt included)."""
    hall = sum(s["hall"] for s in scores)
    nouns = sum(s["nouns"] for s in scores) + 0.001
    return {"CHAIR": 100 * hall / nouns,
            "Cover": 100 * sum(s["cover"] for s in scores) / (sum(s["truth"] for s in scores) + 0.001),
            "Hal": 100 - 100 * sum(1 for s in scores if s["hall"] == 0) / (len(scores) + 0.001),
            "Cog": 100 * sum(s["cog"] for s in scores) / (sum(s["cog_n"] for s in scores) + 0.001)}
