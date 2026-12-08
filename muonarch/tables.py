"""Rebuild the repository's results tables from saved runs."""

import argparse
from pathlib import Path

from muonarch import analysis


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("outdir", nargs="?", type=Path)
    args = parser.parse_args(argv)
    outdir = args.outdir or args.root / "tables"
    results = analysis.load_results(args.root)
    if results.empty:
        parser.error(f"no result JSON files under {args.root / 'results'}")
    logs = analysis.load_logs(args.root)
    print(analysis.main_table(results, outdir))
    hypotheses = outdir / "hypotheses.csv"
    analysis.hypothesis_verdicts(results, logs).to_csv(
        hypotheses, index=False, encoding="utf-8")
    print(hypotheses)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
