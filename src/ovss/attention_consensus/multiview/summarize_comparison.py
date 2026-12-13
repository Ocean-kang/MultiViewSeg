from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


EXPERIMENTS = [
    ("E2", "e2_independent_heads"),
    ("E2-C2", "e2_c2"),
    ("E2-C3", "e2_c3"),
    ("E2-C5", "e2_c5"),
]
ALIGNMENT_METRICS = [
    "foscttm", "mean_rank", "i2t_R@1", "i2t_R@5", "i2t_R@10", "t2i_R@1", "t2i_R@5", "t2i_R@10"
]


def _mean_std(values):
    values = [float(x) for x in values if x is not None]
    if not values:
        return None, None, 0
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0), len(values)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate E2 vs E2-C2/C3/C5 alignment and OVSS results over seeds.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/ah_consensusalign_multiview"),
                        help="Root containing e2_c2/e2_c3/e2_c5 seed folders")
    parser.add_argument("--baseline-root", type=Path, default=None,
                        help="Optional separate root containing the existing e2_independent_heads baseline")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--datasets", default="voc20,context59,coco_stuff171,ade150")
    parser.add_argument("--alignment-filename", default="alignment_multiview.json")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    rows = []
    for label, exp in EXPERIMENTS:
        collected = {metric: [] for metric in ALIGNMENT_METRICS}
        collected.update({f"{dataset}_mIoU": [] for dataset in datasets})
        found_alignment = 0
        for seed in seeds:
            root = args.baseline_root if exp == "e2_independent_heads" and args.baseline_root else args.output_root
            seed_dir = root / exp / f"seed_{seed}"
            alignment_candidates = [seed_dir / args.alignment_filename]
            if exp == "e2_independent_heads":
                alignment_candidates.append(seed_dir / "alignment.json")
            alignment_path = next((path for path in alignment_candidates if path.is_file()), None)
            if alignment_path is not None:
                alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
                summary = alignment.get("summary", {})
                if not summary and alignment.get("results"):
                    results = alignment["results"]
                    for metric in ALIGNMENT_METRICS:
                        values = [item[metric] for item in results if item.get(metric) is not None]
                        if values:
                            summary[metric] = statistics.mean(values)
                for metric in ALIGNMENT_METRICS:
                    if summary.get(metric) is not None:
                        collected[metric].append(summary[metric])
                found_alignment += 1
            for dataset in datasets:
                candidates = [seed_dir / f"{dataset}_fused.json"]
                if exp == "e2_independent_heads":
                    candidates.extend([seed_dir / f"{dataset}_dense.json", seed_dir / f"{dataset}.json"])
                ovss_path = next((path for path in candidates if path.is_file()), None)
                if ovss_path is not None:
                    ovss = json.loads(ovss_path.read_text(encoding="utf-8"))
                    if ovss.get("mIoU") is not None:
                        collected[f"{dataset}_mIoU"].append(ovss["mIoU"])

        row = {
            "experiment": label,
            "experiment_id": exp,
            "requested_seeds": len(seeds),
            "alignment_seeds_found": found_alignment,
        }
        for metric, values in collected.items():
            mean, std, count = _mean_std(values)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_n"] = count
        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["experiment"]
    with args.out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    out_json = args.out_json or args.out_csv.with_suffix(".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Saved comparison CSV: {args.out_csv}")
    print(f"Saved comparison JSON: {out_json}")
    for row in rows:
        f = row.get("foscttm_mean")
        miou = row.get("voc20_mIoU_mean")
        print(f"{row['experiment']}: FOSCTTM={f if f is not None else 'NA'}; VOC20 mIoU={miou if miou is not None else 'NA'}")


if __name__ == "__main__":
    main()
