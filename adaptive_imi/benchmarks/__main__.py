"""python -m adaptive_imi.benchmarks --config run.json"""
import argparse
import json
from . import DatasetRegistry
from .config import RunConfig
from ..models.registry import ModelRegistry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--list-datasets',action='store_true')
    parser.add_argument('--list-models',action='store_true')
    args=parser.parse_args()
    if args.list_datasets:print('\n'.join(DatasetRegistry.names()))
    if args.list_models:print('\n'.join(ModelRegistry.names()))
    if args.config:
        from .runner import run
        print(json.dumps(run(RunConfig.load(args.config)),ensure_ascii=False,indent=2))
    elif not args.list_datasets and not args.list_models:parser.error('provide --config or a list option')


if __name__=='__main__':main()
