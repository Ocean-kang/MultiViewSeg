from __future__ import annotations

import argparse
from pathlib import Path

from ovss.attention_consensus.training.train_consensus import main as train_consensus_main

from ..common import read_json


DEFAULT_CONFIG = Path(__file__).parent / "configs" / "default.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the unchanged E2 trainer using a JSON config plus CLI overrides.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed-index", type=int, default=0, choices=range(5))
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--weighting", choices=["uniform", "agreement"], default=None)
    parser.add_argument("--clusters", type=int, default=None)
    parser.add_argument("--restarts", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = read_json(args.config)
    wp = config.get("wp", {})
    values = {
        "latent_dim": args.latent_dim if args.latent_dim is not None else config.get("latent_dim", 768),
        "weighting": args.weighting if args.weighting is not None else config.get("weighting", "uniform"),
        "clusters": args.clusters if args.clusters is not None else wp.get("num_clusters", 30),
        "restarts": args.restarts if args.restarts is not None else wp.get("num_restarts", 30),
        "batch_size": args.batch_size if args.batch_size is not None else wp.get("batch_size", 10000),
        "iterations": args.iterations if args.iterations is not None else wp.get("num_iterations", 100),
        "workers": args.workers if args.workers is not None else wp.get("num_workers", 4),
        "threads": args.threads if args.threads is not None else wp.get("num_threads", 4),
    }
    forwarded = [
        "--manifest", str(args.manifest),
        "--output", str(args.output),
        "--seed-index", str(args.seed_index),
        "--latent-dim", str(values["latent_dim"]),
        "--weighting", str(values["weighting"]),
        "--clusters", str(values["clusters"]),
        "--restarts", str(values["restarts"]),
        "--batch-size", str(values["batch_size"]),
        "--iterations", str(values["iterations"]),
        "--workers", str(values["workers"]),
        "--threads", str(values["threads"]),
    ]
    if args.overwrite:
        forwarded.append("--overwrite")
    train_consensus_main(forwarded)


if __name__ == "__main__":
    main()
