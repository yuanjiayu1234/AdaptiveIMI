"""Score a dataset or measure fixed-length generation with the same model and inputs."""
import argparse
import json
from pathlib import Path

from . import DatasetRegistry
from .config import RunConfig
from ..models.registry import ModelRegistry


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m adaptive_imi.benchmarks", description=__doc__, argument_default=argparse.SUPPRESS)
    from ..plugins import load_plugins
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--plugin", action="append", default=[])
    plugin_args, remaining = bootstrap.parse_known_args(argv)
    try:
        load_plugins(*plugin_args.plugin)
    except ValueError as exc:
        parser.error(str(exc))
    parser.allow_abbrev = False
    parser.add_argument("--plugin", action="append", help="Trusted module with register(); repeatable")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument("--config", help="JSON configuration instead of inline run options")
    parser.add_argument("--model", help="Local checkpoint directory")
    parser.add_argument("--qwen3-yarn", action="store_true", help="Enable static 4x YaRN for Qwen3")
    parser.add_argument("--dataset", choices=DatasetRegistry.names())
    parser.add_argument("--task")
    parser.add_argument("--input", help="Prepared dataset file or task directory")
    parser.add_argument("--output", help="New predictions JSONL file")
    parser.add_argument("--start", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--method", choices=["adaptive_imi", "full"])
    parser.add_argument("--partition", help="Matching learned partition JSON (default: sequential pairs)")
    parser.add_argument("--budget", type=float, help="Middle-token retrieval fraction (default: 0.10)")
    parser.add_argument("--devices", help="Comma-separated visible GPU indices (default: 0)")
    parser.add_argument("--batch-size", type=int, help="Maximum requests per device (default: 1)")
    parser.add_argument("--joint-decode", action="store_true", help="Share projections across lengths")
    parser.add_argument("--mode", choices=["quality", "performance"])
    parser.add_argument("--input-length", type=int, help="Exact real prompt prefix length in performance mode")
    parser.add_argument("--max-tokens", "--output-length", type=int, dest="max_tokens")
    args = vars(parser.parse_args(remaining))
    listing = False
    if args.pop("list_models", False):
        print("\n".join(ModelRegistry.names()))
        listing = True
    if args.pop("list_datasets", False):
        print("\n".join(DatasetRegistry.names()))
        listing = True
    if listing and not args:
        return None
    try:
        if "config" in args:
            if len(args) != 1:
                parser.error("use --config or inline options separately")
            return RunConfig.load(args["config"])
        for name in ("model", "dataset", "input", "output"):
            if not args.get(name):
                parser.error(f"--{name} is required without --config")
        if args["dataset"] in ("ruler", "longbench") and not args.get("task"):
            parser.error("--task is required for this dataset")
        method = args.get("method", "adaptive_imi")
        model = dict(path=str(Path(args["model"]).expanduser().resolve()), dtype="bf16",
                     devices=[int(d) for d in args.get("devices", "0").split(",")],
                     qwen3_yarn=args.get("qwen3_yarn", False))
        data = dict(split="validation" if args["dataset"] == "ruler" else "test",
                    name=args["dataset"], task=args.get("task"), path=args["input"],
                    start=args.get("start", 0), limit=args.get("limit"))
        inference = dict(backend=method, prefill_chunk_size=2048,
                         batch_size=args.get("batch_size", 1), joint_decode=args.get("joint_decode", False),
                         mode=args.get("mode", "quality"), input_length=args.get("input_length"))
        if "max_tokens" in args:
            if args["max_tokens"] < 1:
                parser.error("--max-tokens must be positive")
            inference["sampling"] = dict(max_tokens=args["max_tokens"])
        if method == "adaptive_imi":
            imi = dict(k_policy="adaptive", candidate_mode="all", partition="sequential_rope_pairs",
                       retrieval_budget=args.get("budget", 0.10))
            if "partition" in args:
                imi.update(partition="learned", partition_path=str(Path(args["partition"]).resolve()))
            inference["imi"] = imi
        elif "budget" in args or "partition" in args:
            parser.error("--budget and --partition require adaptive_imi")
        if not data["path"].startswith("hf://"):
            data["path"] = str(Path(data["path"]).expanduser().resolve())
        return RunConfig.from_dict(dict(model=model, dataset=data, inference=inference,
                                        output=str(Path(args["output"]).expanduser().resolve())))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def main():
    config = parse_args()
    if config is not None:
        from .runner import run
        print(json.dumps(run(config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
