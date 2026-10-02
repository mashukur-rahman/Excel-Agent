from typing import Protocol
from dataclasses import dataclass, field

@dataclass
class ExtractionResult:
    file_id: str
    predicted_json: dict          # your model's raw output
    input_tokens: int
    output_tokens: int
    latency_s: float
    raw_response: dict | None = None   # keep for debugging

# class Extractor(Protocol):
#     def extract(self, file_path: str) -> ExtractionResult: ...



@dataclass
class TableMatch:
    pred_table_idx: int | None   # None = unmatched (missed table)
    gt_table_idx: int | None     # None = unmatched (hallucinated table)
    similarity: float

# class TableMatcher(Protocol):
#     def match(self, predicted_tables: list[dict], gt_tables: list[dict]) -> list[TableMatch]: ...


@dataclass
class ScoreResult:
    name: str
    value: float
    details: dict = field(default_factory=dict)

# class Scorer(Protocol):
#     def score(self, matches: list[TableMatch], predicted: dict, ground_truth: dict) -> list[ScoreResult]: ...