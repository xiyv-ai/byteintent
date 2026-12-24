"""Command line interface. Run from the project root."""

import argparse
import json
from pathlib import Path

from . import ablation, benchmark, transfer
from .inference import predict


def main():
    parser = argparse.ArgumentParser(prog="python -m byteintent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmark", help="Run all 35 base settings and export seed-7 bundles")
    commands.add_parser("ablation", help="Measure augmentation against prior benchmark predictions")
    commands.add_parser("transfer", help="Check deletion and repetition with paired retraining")
    commands.add_parser("all", help="Run all three experiments and generate analysis figures")
    query = commands.add_parser("predict", help="Show BPE pieces and ranked intents")
    query.add_argument("text")
    query.add_argument("--model", type=Path, default=Path("artifacts/mlp.npz"))
    query.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    try:
        if args.command == "predict":
            print(
                json.dumps(predict(args.model, args.text, args.top), indent=2, ensure_ascii=False)
            )
            return
        for script in (benchmark, ablation, transfer):
            if args.command in (script.__name__.split(".")[-1], "all"):
                script.run()
        if args.command == "all":
            from . import analysis, plot

            analysis.main()
            plot.main()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
