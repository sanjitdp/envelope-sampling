import argparse
import json
from pathlib import Path

from envelope_sampling.io import read_json


def main():
    parser = argparse.ArgumentParser(
        description="Clinical acquisition, evidence-grounded rubric repair, DPO, and evaluation"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    prepare = subs.add_parser("prepare")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--cache", default="data/clinical")
    for name in ["run", "plan", "run-grid"]:
        p = subs.add_parser(name)
        p.add_argument("--config", default="configs/clinical/paper.json")
        p.add_argument("--output", default="runs/clinical")
        p.add_argument("--cache", default="data/clinical")
        p.add_argument("--cache-only", action="store_true")
        if name == "run-grid":
            p.add_argument("--grid", default="configs/clinical/primary.json")
    p = subs.add_parser("report")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p = subs.add_parser("plot")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--feedback", type=int, default=8)
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--M", type=float, default=1.0)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare_aci

        prepare_aci(args.output, Path(args.cache) / "aci")
    elif args.command in ["run", "plan", "run-grid"]:
        from .pipeline import run, run_grid, validate_config

        config = validate_config(read_json(args.config))
        if args.command == "plan":
            print(
                json.dumps(
                    {
                        "config": config,
                        "stages": [
                            "prepare",
                            "base_pool_and_T0",
                            "original_judge",
                            "train_q64",
                            "independent_calibration",
                            "fresh_rejection",
                            "reference",
                            "edit",
                            "regrade_pool",
                            "DPO",
                            "paired_evaluation",
                        ],
                        "calls": "run and run-grid perform model/API calls; plan does none.",
                    },
                    indent=2,
                )
            )
        elif args.command == "run-grid":
            run_grid(args.config, args.grid, args.output, args.cache, args.cache_only)
        else:
            run(args.config, args.output, args.cache, args.cache_only)
    elif args.command == "report":
        from .report import summarize

        paths = sorted(Path(args.input).glob("cells/*/aci_endpoint_*.json"))
        if not paths:
            parser.error("No completed endpoint files found")
        summarize([read_json(p) for p in paths], args.output)
    else:
        from .plot import plot

        plot(args.input, args.output, args.feedback, args.alpha, args.M)


if __name__ == "__main__":
    main()
