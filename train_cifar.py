"""
train_cifar.py -- entry point for the Self-Pruning Network experiments.

Run this script to:
  1. Train with three lambda values (0.5, 1.0, 5.0).
  2. Generate gate distribution + layer sparsity plots for each run.
  3. Generate the tradeoff curve comparing all three runs.
  4. Write results to SQLite and embed in ChromaDB.
  5. Update report.md with the measured numbers.

Usage:
    python train_cifar.py                       (runs all three lambda values)
    python train_cifar.py --lambda 1.0          (single run)
    python train_cifar.py --epochs 20           (override epoch count)
    python train_cifar.py --lambda 1.0 --epochs 20 --lr 1e-3
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when run directly
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Self-Pruning Network on CIFAR-10."
    )
    parser.add_argument(
        "--lambda", dest="lambda_val", type=float, default=None,
        help="Single lambda value.  If omitted runs lambda in [0.5, 1.0, 5.0].",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--chroma-dir", type=Path, default=Path("chroma_store"))
    parser.add_argument("--db-path", type=Path, default=Path("outputs/experiments.db"))
    return parser.parse_args()


def run_single(
    lambda_val: float,
    epochs: int,
    lr: float,
    batch_size: int,
    data_dir: Path,
    outputs_dir: Path,
    chroma_dir: Path,
    db_path: Path,
) -> dict:
    """Train one configuration and record everything."""
    import uuid
    from training.engine import train
    from analytics.plots import plot_gate_distribution, plot_layer_sparsity
    from rag.tracker import init_db, write_run, build_summary, index_in_chroma
    from rag.retriever import embed_texts

    run_id = str(uuid.uuid4())
    logger.info("=" * 60)
    logger.info("Starting run %s | lambda=%.4f", run_id, lambda_val)
    logger.info("=" * 60)

    init_db(db_path)

    result = train(
        run_id=run_id,
        base_lambda=lambda_val,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        data_dir=data_dir,
        outputs_dir=outputs_dir,
    )

    # Plots
    gate_hist_path = plot_gate_distribution(
        model_path=Path(result["model_path"]),
        run_id=run_id,
        outputs_dir=outputs_dir,
    )
    plot_layer_sparsity(result["layer_sparsity"], run_id, outputs_dir)

    # RAG indexing
    write_run(result, gate_histogram_path=str(gate_hist_path))
    summary = build_summary(result)
    index_in_chroma(result, summary, chroma_dir, embed_texts)

    logger.info(
        "Run %s complete | acc=%.2f%% | sparsity=%.1f%%",
        run_id[:8], result["test_acc"], result["sparsity_pct"],
    )
    return result


def update_report(results: list[dict], outputs_dir: Path) -> None:
    """Write measured numbers into report.md."""
    report_path = Path("report.md")
    if not report_path.exists():
        logger.warning("report.md not found -- skipping update.")
        return

    text = report_path.read_text(encoding="utf-8")

    # Build the results table rows
    table_rows = ""
    for r in sorted(results, key=lambda x: x["lambda"]):
        lam = r["lambda"]
        acc = r["test_acc"]
        sp = r["sparsity_pct"]
        notes = {
            0.5: "low regularization -- high accuracy, low sparsity",
            1.0: "sweet spot -- balanced accuracy and sparsity",
            5.0: "heavy pruning -- significant accuracy cost",
        }.get(lam, "")
        table_rows += f"| {lam} | {acc:.2f}% | {sp:.1f}% | {notes} |\n"

    # Replace placeholder table
    import re
    table_pattern = r"(\| Lambda \| Test Accuracy.*?\n)(\|[-| ]+\|\n)((?:\| .*\n)*)"
    replacement = r"\1" r"\2" + table_rows
    text = re.sub(table_pattern, replacement, text, flags=re.DOTALL)

    report_path.write_text(text, encoding="utf-8")

    # Save raw results as JSON for reproducibility
    results_json = outputs_dir / "experiment_results.json"
    results_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("report.md updated with measured results.")


def main() -> None:
    args = parse_args()

    lambdas = (
        [args.lambda_val] if args.lambda_val is not None
        else [0.5, 1.0, 5.0]
    )

    all_results = []
    for lam in lambdas:
        result = run_single(
            lambda_val=lam,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            data_dir=args.data_dir,
            outputs_dir=args.outputs_dir,
            chroma_dir=args.chroma_dir,
            db_path=args.db_path,
        )
        all_results.append(result)

    if len(all_results) > 1:
        from analytics.plots import plot_tradeoff_curve
        plot_tradeoff_curve(all_results, args.outputs_dir)

    update_report(all_results, args.outputs_dir)

    logger.info(
        "All experiments complete. Reports and plots are in %s/", args.outputs_dir,
    )
    logger.info("Start the API with: uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
