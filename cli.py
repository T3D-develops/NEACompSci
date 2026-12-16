"""Run an assessment from the command line, without the interface.

Example (the 2025 Dava Moor fire):
    python cli.py --north 57.50 --south 57.33 --west -3.85 --east -3.55 \\
        --start 2025-07-05 --end 2025-08-20 --recovery
"""

from __future__ import annotations

import argparse
import sys
from datetime import date

import validation
from area import AreaOfInterest
from config import Config
from pipeline import Cancelled, Pipeline
from stack import ProcessingError
from catalogue import CatalogueError
from report import ReportError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wildfire burn severity and recovery.")
    for edge in ("north", "south", "west", "east"):
        parser.add_argument(f"--{edge}", type=float, required=True, help=f"{edge} edge (degrees)")
    parser.add_argument("--start", type=date.fromisoformat, required=True,
                        help="look for after-fire images from this date (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, required=True,
                        help="up to this date (YYYY-MM-DD)")
    parser.add_argument("--recovery", action="store_true", help="also track recovery")
    parser.add_argument("--out", help="output folder (default: from config.json)")
    args = parser.parse_args(argv)

    try:
        aoi = AreaOfInterest.from_bbox(args.north, args.south, args.west, args.east)
        validation.validate_date_window(args.start, args.end)
    except validation.ValidationError as error:
        print(f"Input error: {error}", file=sys.stderr)
        return 2

    config = Config.load()
    pipeline = Pipeline(config, progress=lambda n, total, msg: print(f"[{n}/{total}] {msg}"))
    try:
        result = pipeline.run_assessment(aoi, args.start, args.end,
                                         recovery=args.recovery, out_dir=args.out)
    except (ProcessingError, CatalogueError, ReportError, Cancelled) as error:
        print(f"\n{error}", file=sys.stderr)
        return 1

    print("\n" + result.verdict)
    print(f"After-fire image: {result.post_record.sensor} {result.post_record.acq_date}")
    print(f"Before-fire image(s): {', '.join(result.baseline.dates)}")
    print("\nHectares by severity class:")
    for row in result.summary:
        print(f"  {row.name:<14} {row.hectares:>10,.1f} +/- {row.uncertainty:,.1f}")
    if result.recovery:
        print("\nRecovery relative to the control area:")
        for day, d, pct in result.recovery:
            print(f"  {day}  d = {d:+.3f}  recovered {pct:5.1f}%")
    if result.recovery_note:
        print(f"\n{result.recovery_note}")
    for note in result.notes:
        print(f"Note: {note}")
    print("\nFiles written:")
    for path in result.outputs:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
