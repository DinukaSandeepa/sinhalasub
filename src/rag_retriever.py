"""TF-IDF retriever over dataset.jsonl: finds similar EN lines to use as few-shot examples."""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class Retriever:
    def __init__(self, dataset_path: Path):
        self.pairs: list[dict] = []
        if dataset_path.exists():
            with dataset_path.open(encoding="utf-8") as f:
                self.pairs = [json.loads(line) for line in f if line.strip()]
        self.vectorizer = self.matrix = None
        if self.pairs:
            # char n-grams cope with slang, contractions and typos better than whole words
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                              lowercase=True, sublinear_tf=True, min_df=1)
            self.matrix = self.vectorizer.fit_transform(p["text_input"] for p in self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def search(self, queries: list[str], k_per_query: int = 2, max_total: int = 30,
               min_score: float = 0.25) -> list[dict]:
        """Top matches for each query, deduplicated, best first."""
        if self.matrix is None or not queries:
            return []
        scores = linear_kernel(self.vectorizer.transform(queries), self.matrix)
        best: dict[int, float] = {}
        for row in scores:
            for idx in row.argsort()[::-1][:k_per_query]:
                if row[idx] >= min_score:
                    best[idx] = max(best.get(idx, 0.0), float(row[idx]))
        ranked = sorted(best, key=best.get, reverse=True)[:max_total]
        return [self.pairs[i] for i in ranked]
