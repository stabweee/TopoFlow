"""Ingest an authentic RITIS / NPMRDS probe-speed export into the telemetry lakehouse.

Download a 5-minute (or 1-minute) export for the corridor TMCs from the RITIS Massive
Data Downloader with your own account, unzip it, and point ``--export-dir`` at the folder
holding ``TMC_Identification.csv`` and the readings CSV. TMCs are mapped onto
data/interim/geo/stations_100m.parquet, readings are validated, binned to 5 minutes and
appended to data/raw/telemetry/ (Hive partitions). The station -> TMC map is written to
data/interim/telemetry/ and a space-time speed heatmap to outputs/figures/phase2/.

Example:
    uv run python scripts/ingest_authentic_telemetry.py --export-dir data/raw/ritis/<export>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import polars as pl

from topoflow.config import get_settings
from topoflow.ingestion.ritis import (
    DEFAULT_EDGE_WINDOW_M,
    DEFAULT_HEADING_TOLERANCE_DEG,
    DEFAULT_SNAP_TOLERANCE_M,
    DEFAULT_SOURCE_TIMEZONE,
    find_ritis_export_files,
    ingest_ritis_export,
)
from topoflow.visualization.telemetry_plot import plot_speed_heatmap

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for RITIS export ingestion."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--export-dir",
        type=Path,
        required=True,
        help="Unzipped RITIS export folder (TMC_Identification.csv + one readings CSV).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.raw_data_dir / "telemetry",
        help="Telemetry lakehouse root (append-only Hive partitions).",
    )
    parser.add_argument(
        "--station-map-out",
        type=Path,
        default=settings.interim_data_dir / "telemetry" / "ritis_tmc_station_map.parquet",
        help="Where to write the station -> TMC assignment.",
    )
    parser.add_argument(
        "--figure-out",
        type=Path,
        default=settings.project_root
        / "outputs"
        / "figures"
        / "phase2"
        / "p2_ritis_speed_heatmap.png",
        help="Where to write the space-time speed heatmap.",
    )
    parser.add_argument(
        "--source-timezone",
        default=DEFAULT_SOURCE_TIMEZONE,
        help="IANA time zone of naive RITIS timestamps.",
    )
    parser.add_argument(
        "--snap-tolerance-m",
        type=float,
        default=DEFAULT_SNAP_TOLERANCE_M,
        help="Max TMC endpoint-to-station distance (m) to count as inside a corridor.",
    )
    parser.add_argument(
        "--heading-tolerance-deg",
        type=float,
        default=DEFAULT_HEADING_TOLERANCE_DEG,
        help="Max TMC chord vs. station heading difference for TMCs crossing a corridor edge.",
    )
    parser.add_argument(
        "--edge-window-m",
        type=float,
        default=DEFAULT_EDGE_WINDOW_M,
        help="How close (chainage, m) to a corridor edge an outside TMC endpoint must snap.",
    )
    parser.add_argument(
        "--include-historical-fill",
        action="store_true",
        help="Keep INRIX confidence_score == 10 rows (historical averages, not observations).",
    )
    parser.add_argument(
        "--lenient",
        action="store_true",
        help="Drop (and log) rows violating the telemetry contract instead of failing.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Process without writing anything.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run RITIS ingestion end to end."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    settings = get_settings()

    stations_path = settings.interim_data_dir / "geo" / "stations_100m.parquet"
    if not stations_path.exists():
        raise FileNotFoundError(
            f"Stations dataset not found at {stations_path}; run scripts/discretize_corridors.py."
        )
    stations = pl.read_parquet(stations_path).drop("geometry", strict=False)

    tmc_path, readings_path = find_ritis_export_files(args.export_dir)
    logger.info("TMC file: %s | readings: %s", tmc_path.name, readings_path.name)

    result = ingest_ritis_export(
        tmc_path,
        readings_path,
        stations,
        args.output_dir,
        source_timezone=args.source_timezone,
        include_historical_fill=args.include_historical_fill,
        snap_tolerance_m=args.snap_tolerance_m,
        heading_tolerance_deg=args.heading_tolerance_deg,
        edge_window_m=args.edge_window_m,
        strict=not args.lenient,
        dry_run=args.dry_run,
        station_map_path=args.station_map_out,
    )

    telemetry = result.telemetry
    if telemetry.is_empty():
        logger.warning("No telemetry rows mapped to corridor stations; nothing to plot.")
        return

    summary = (
        telemetry.group_by("corridor", "direction")
        .agg(
            rows=pl.len(),
            stations=pl.col("segment_id").n_unique(),
            first=pl.col("timestamp_utc").min(),
            last=pl.col("timestamp_utc").max(),
            median_speed=pl.col("speed_mph").median().round(1),
        )
        .sort("corridor", "direction")
    )
    for row in summary.iter_rows(named=True):  # one log line per corridor-direction
        logger.info(
            "%s/%s: %d rows, %d stations, %s -> %s, median %.1f mph",
            row["corridor"],
            row["direction"],
            row["rows"],
            row["stations"],
            row["first"],
            row["last"],
            row["median_speed"],
        )

    if not args.dry_run:
        plot_speed_heatmap(
            telemetry,
            stations,
            args.figure_out,
            title=f"RITIS probe speeds, {readings_path.stem} (5-minute epochs)",
        )


if __name__ == "__main__":
    main()
