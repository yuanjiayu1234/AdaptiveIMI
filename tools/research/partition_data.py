"""Build provenance-tagged, document-disjoint train/validation/test JSONL."""
import argparse
import json
from pathlib import Path
from examples.partition_tools.data import prepare

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', default=str(Path(__file__).resolve().parents[2] / 'data/calibration'))
    p.add_argument('--output-dir', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--chunk-chars', type=int, default=600000)
    p.add_argument('--min-chars', type=int, default=32000)
    a = p.parse_args()
    print(json.dumps(prepare(a.source_root,a.output_dir,a.seed,a.chunk_chars,a.min_chars)))


if __name__ == '__main__':
    main()
