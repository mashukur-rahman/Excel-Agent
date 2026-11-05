class BenchmarkRunner:
    def __init__(self, extractor: Extractor, matcher: TableMatcher, scorers: list[Scorer]):
        self.extractor = extractor
        self.matcher = matcher
        self.scorers = scorers

    def run_one(self, file_path: str, gt_path: str) -> dict:
        gt = load_ground_truth(gt_path)                       # 1. load truth
        result = self.extractor.extract(file_path)            # 2. your existing code runs here
        matches = self.matcher.match(
            result.predicted_json["tables"], gt["tables"]      # 3. align tables once
        )
        scores = []
        for scorer in self.scorers:                            # 4. every metric reuses `matches`
            scores.extend(scorer.score(matches, result.predicted_json, gt))

        return {
            "file_id": result.file_id,
            "tokens": {"in": result.input_tokens, "out": result.output_tokens},
            "scores": {s.name: s.value for s in scores},
            "details": {s.name: s.details for s in scores},
        }

    def run_all(self, file_pairs: list[tuple[str, str]]) -> list[dict]:
        return [self.run_one(f, gt) for f, gt in file_pairs]   # persist to JSONL as you go