import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


class BM25:
    def __init__(self, passages: dict[str, str]):
        self.ids = list(passages)
        corpus = [tokenize(passage) for passage in passages.values()]
        self.index = BM25Okapi(corpus) if any(corpus) else None
        self.postings: dict[str, set[int]] = defaultdict(set)
        for index, tokens in enumerate(corpus):
            for token in set(tokens):
                self.postings[token].add(index)
        if self.index is not None:
            self.index.idf = {
                term: math.log1p((len(corpus) - len(ids) + 0.5) / (len(ids) + 0.5))
                for term, ids in self.postings.items()
            }

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        terms = tokenize(query)
        if self.index is None or not terms:
            return []
        matches = sorted(set().union(*(self.postings.get(term, set()) for term in terms)))
        if not matches:
            return []
        # Only candidates with a term match enter the sparse ranking.
        scores = np.asarray(self.index.get_batch_scores(terms, matches))
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(self.ids[matches[i]], float(scores[i])) for i in order]


def reciprocal_rank_fusion(
    *rankings: Iterable[str],
    constant: int = 60,
    tie_key: Callable[[str], object] = str,
) -> list[tuple[str, float]]:
    if constant < 0:
        raise ValueError("The RRF constant must be nonnegative.")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            scores[item] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], tie_key(item[0])))
