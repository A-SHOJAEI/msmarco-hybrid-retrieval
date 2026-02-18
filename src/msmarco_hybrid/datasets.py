from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from msmarco_hybrid.utils import read_tsv


class TriplesDataset(Dataset[dict[str, str]]):
    def __init__(
        self,
        processed_dir: str | Path,
        use_hard_negatives: bool,
        seed: int,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.use_hard_negatives = use_hard_negatives
        self.rng = random.Random(seed)

        collection_rows = read_tsv(self.processed_dir / "collection.tsv")
        query_rows = read_tsv(self.processed_dir / "queries.train.tsv")
        triples_rows = read_tsv(self.processed_dir / "triples.train.small.tsv")

        self.collection = {row[0]: row[1] for row in collection_rows if len(row) >= 2}
        self.queries = {row[0]: row[1] for row in query_rows if len(row) >= 2}
        self.all_passages = list(self.collection.values())

        self.samples: list[dict[str, str]] = []
        for row in triples_rows:
            if len(row) < 3:
                continue

            if row[0] in self.queries and row[1] in self.collection and row[2] in self.collection:
                q_text = self.queries[row[0]]
                pos_text = self.collection[row[1]]
                neg_text = self.collection[row[2]]
                pos_key = row[1]
            else:
                q_text, pos_text, neg_text = row[:3]
                pos_key = pos_text

            self.samples.append(
                {
                    "query": q_text,
                    "positive": pos_text,
                    "negative": neg_text,
                    "positive_key": pos_key,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, str]:
        sample = dict(self.samples[idx])

        if not self.use_hard_negatives:
            if self.all_passages:
                for _ in range(20):
                    candidate = self.rng.choice(self.all_passages)
                    if candidate != sample["positive"]:
                        sample["negative"] = candidate
                        break

        return sample


def collate_raw_text(batch: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {
        "queries": [item["query"] for item in batch],
        "positives": [item["positive"] for item in batch],
        "negatives": [item["negative"] for item in batch],
    }
