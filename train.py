"""AgroVision AI command line entry point.

Examples
--------
    python train.py --prepare-data                 # download/verify dataset + EDA plots
    python train.py --profile quick                # train all 3 models (quick CPU profile) + evaluate
    python train.py --profile quick --models mobilenetv3 --resume
    python train.py --profile full --epochs 5      # full-dataset training
    python train.py --evaluate-only --profile quick
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _setup_logging() -> None:
    from backend import config as cfg

    cfg.ensure_dirs()
    log_file = cfg.path_of("logs_dir") / "training.log"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def _print_summary(result: dict) -> None:
    lb = result["leaderboard"]
    print("\n" + "=" * 96)
    print(f"AGROVISION AI - TRAINING SUMMARY (profile: {lb['profile']} | full dataset: {lb['is_full_dataset']})")
    print("=" * 96)
    print(f"{'Model':<20}{'Params':>12}{'Size MB':>10}{'Val Acc':>10}{'Val F1*':>10}{'Test Acc':>10}{'Test F1':>10}  Best")
    for e in lb["models"]:
        test = e["test"] or {}
        print(f"{e['display_name']:<20}{e['num_parameters']:>12,}{e['model_size_mb']:>10.2f}"
              f"{e['val']['accuracy']:>10.4f}{e['val']['f1_macro']:>10.4f}"
              f"{test.get('accuracy', float('nan')):>10.4f}{test.get('f1_macro', float('nan')):>10.4f}"
              f"  {'<-- BEST' if e['is_best'] else ''}")
    print("-" * 96)
    print(f"Selection metric: validation macro F1. Test metrics reported only for the selected model.")
    print(f"Note: {lb['dataset']['benchmark_note']}")
    print("=" * 96 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="AgroVision AI training / evaluation CLI")
    parser.add_argument("--models", default="all",
                        help="all or comma-separated subset of: custom_cnn,mobilenetv3,efficientnet_b0")
    parser.add_argument("--profile", default="quick", choices=["quick", "full"],
                        help="quick = CPU subset profile, full = complete dataset")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs per model")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from last checkpoint")
    parser.add_argument("--run-id", default=None, help="Optional run identifier")
    parser.add_argument("--prepare-data", action="store_true", help="Only download dataset, verify and build EDA plots")
    parser.add_argument("--evaluate-only", action="store_true", help="Skip training; re-run evaluation and leaderboard")
    args = parser.parse_args()

    _setup_logging()
    logging.getLogger(__name__).info("AgroVision AI - train.py %s", " ".join(sys.argv[1:]))

    from backend import config as cfg

    cfg.ensure_dirs()

    if args.prepare_data:
        from backend.dataset.download import download_dataset
        from backend.dataset.exploration import run_exploration

        download_dataset(progress=print)
        run_exploration(progress=print)
        print("Dataset prepared and EDA plots generated in artifacts/plots/.")
        return

    if args.evaluate_only:
        from backend.evaluation.comparison import run_evaluation

        lb = run_evaluation(args.profile, progress=print)
        _print_summary({"leaderboard": lb})
        return

    from backend.training.train_all import run_training

    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    result = run_training(models=args.models, profile=args.profile, epochs=args.epochs, resume=args.resume,
                          batch_size=args.batch_size, run_id=run_id, progress=None)
    _print_summary(result)


if __name__ == "__main__":
    main()
