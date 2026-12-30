"""A local JSONL adapter for raw prompts with one or more accepted answers."""
from adaptive_imi.benchmarks import BenchmarkSample, DatasetRegistry
from adaptive_imi.benchmarks.base import BaseDataset


class ExactMatch(BaseDataset):
    def __init__(self, task=None):
        self.task = task

    def parse(self, row, index):
        prompt, answers = row.get("prompt"), row.get("answers")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"row {index}: expected nonempty prompt")
        if not isinstance(answers, list) or not answers or not all(
                isinstance(a, str) and a.strip() for a in answers):
            raise ValueError(f"row {index}: expected a list of nonempty answers")
        return BenchmarkSample(id=str(row.get("id", index)), prompt=prompt,
                               answers=tuple(answers), max_tokens=32, use_chat_template=False)

    def score(self, prediction, sample):
        return float(any(prediction.strip() == a.strip() for a in sample.answers))


def register():
    DatasetRegistry.register("exact_match")(ExactMatch)
