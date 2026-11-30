"""RITIS / NPMRDS probe-speed export ingestion (TF-020).

A RITIS Massive Data Downloader export is a folder holding two CSVs:

* ``TMC_Identification.csv``: one row per TMC (Traffic Message Channel) segment with
  ``tmc``, ``road``, ``direction`` and ``start_/end_latitude/longitude``.
* The readings file: ``tmc_code``, ``measurement_tstamp`` (local wall-clock time unless
  an offset is given), ``speed`` (mph) and, depending on the product, ``reference_speed``
  (empirical free-flow speed), ``confidence_score`` (INRIX: 30 real-time, 20 blended,
  10 historical fill) and ``cvalue`` (0-100 confidence).

TMC segments are mapped onto the canonical 100 m stations geometrically, in EPSG:26918:
each TMC endpoint is snapped to the nearest station on the same route, and a TMC
covers every station of one travel direction whose chainage lies in
``[start_chainage, end_chainage)``. Direction comes from the data, not from road labels:
chainage increases in the direction of travel, so on the correct carriageway the start
endpoint precedes the end endpoint. A TMC that runs past a corridor edge (an endpoint
outside the snap tolerance) is kept only when that endpoint projects beyond the matching
edge station along its heading and the TMC chord points the same way as the corridor.

Every station inside a TMC receives that TMC's segment speed: a probe TMC speed is a
space-mean over the whole segment, so the effective spatial resolution is the TMC
length, not 100 m. The station map is returned (and can be persisted) so downstream
consumers can see which stations share a reading.

Provenance rules: nothing is invented. Volume and occupancy are not measured by probe
data and stay null; missing speeds are dropped, not zero-filled; INRIX historical-fill
rows (``confidence_score == 10``) are dropped unless explicitly requested; exports
coarser than 5 minutes are refused rather than presented as 5-minute data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyproj

from topoflow.constants import CRS_METRIC, CRS_WGS84
from topoflow.ingestion.schemas import TELEMETRY_POLARS_SCHEMA
from topoflow.ingestion.traffic_telemetry import (
    aggregate_telemetry_5min,
    validate_telemetry,
    write_partitioned_telemetry,
)

logger = logging.getLogger(__name__)

TMC_IDENTIFICATION_FILENAME = "TMC_Identification.csv"
DEFAULT_SOURCE_TIMEZONE = "America/New_York"
INRIX_HISTORICAL_FILL_SCORE = 10.0
TARGET_RESOLUTION_MINUTES = 5

DEFAULT_SNAP_TOLERANCE_M = 150.0
DEFAULT_HEADING_TOLERANCE_DEG = 60.0
DEFAULT_EDGE_WINDOW_M = 300.0

TMC_REQUIRED_COLUMNS: tuple[str, ...] = (
    "tmc_code",
    "road",
    "direction",
    "start_latitude",
    "start_longitude",
    "end_latitude",
    "end_longitude",
)
_TMC_COORD_COLUMNS: tuple[str, ...] = TMC_REQUIRED_COLUMNS[3:]

READING_REQUIRED_COLUMNS: tuple[str, ...] = ("tmc_code", "measurement_tstamp", "speed")
READING_OPTIONAL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "reference_speed",
    "confidence_score",
    "cvalue",
)

STATION_REQUIRED_COLUMNS: tuple[str, ...] = (
    "segment_id",
    "corridor_id",
    "direction",
    "route",
    "chainage_m",
    "easting",
    "northing",
    "heading_deg",
)

STATION_MAP_SCHEMA = pl.Schema(
    {
        "segment_id": pl.Utf8,
        "corridor": pl.Utf8,
        "direction": pl.Utf8,
        "chainage_m": pl.Float64,
        "tmc_code": pl.Utf8,
        "start_snap_m": pl.Float64,
        "end_snap_m": pl.Float64,
    }
)

# A UTC offset only counts when it follows a time component, so "2026-07-01" is not
# mistaken for an offset-aware value.
_OFFSET_PATTERN = r"\d{2}:\d{2}(:\d{2}(\.\d+)?)?\s*(Z|[+-]\d{2}(:?\d{2})?)$"


@dataclass(frozen=True)
class RitisIngestResult:
    """Output of :func:`ingest_ritis_export`.

    Attributes:
        telemetry: Validated 5-minute telemetry (aggregated schema of
            ``aggregate_telemetry_5min``).
        station_map: Station -> TMC assignment (``STATION_MAP_SCHEMA``).
    """

    telemetry: pl.DataFrame
    station_map: pl.DataFrame


def _read_csv_as_text(path: Path | str) -> pl.DataFrame:
    """Read a CSV with every column as stripped text; blank cells become null."""
    df = pl.read_csv(path, infer_schema_length=0)
    df = df.rename({c: c.strip().lower() for c in df.columns})
    return df.with_columns(
        pl.when(pl.col(c).str.strip_chars() == "")
        .then(None)
        .otherwise(pl.col(c).str.strip_chars())
        .alias(c)
        for c in df.columns
    )


def _normalize_tmc_column(df: pl.DataFrame) -> pl.DataFrame:
    """RITIS names the TMC id ``tmc`` in identification files and ``tmc_code`` in readings."""
    if "tmc_code" not in df.columns and "tmc" in df.columns:
        df = df.rename({"tmc": "tmc_code"})
    return df


def _require_columns(df: pl.DataFrame, required: tuple[str, ...], what: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{what} is missing required columns: {', '.join(missing)}")


def _cast_numeric_strict(df: pl.DataFrame, columns: tuple[str, ...], what: str) -> pl.DataFrame:
    """Cast text columns to Float64, raising if any non-blank value fails to parse."""
    cast = df.with_columns(pl.col(c).cast(pl.Float64, strict=False) for c in columns)
    counts = {c: int((df[c].is_not_null() & cast[c].is_null()).sum()) for c in columns}
    failures = {c: n for c, n in counts.items() if n}
    if failures:
        raise ValueError(f"{what} has unparseable numeric values: {failures}")
    return cast


def read_ritis_tmc_identification(path: Path | str) -> pl.DataFrame:
    """Read and validate a RITIS ``TMC_Identification.csv``.

    Args:
        path: Path to the identification CSV.

    Returns:
        One row per TMC with ``tmc_code``, ``road``, ``direction`` and Float64
        ``start_/end_latitude/longitude`` (plus any other source columns, as text).

    Raises:
        ValueError: If required columns are absent, a coordinate is missing or
            unparseable, or one TMC code is listed with conflicting geometry.
    """
    df = _normalize_tmc_column(_read_csv_as_text(path))
    _require_columns(df, TMC_REQUIRED_COLUMNS, "TMC identification file")
    df = _cast_numeric_strict(df, _TMC_COORD_COLUMNS, "TMC identification file")

    null_rows = df.filter(pl.any_horizontal(pl.col(c).is_null() for c in TMC_REQUIRED_COLUMNS))
    if null_rows.height:
        raise ValueError(
            f"TMC identification file has {null_rows.height} row(s) with missing "
            f"identifier, road, direction or coordinates "
            f"(e.g. tmc_code={null_rows['tmc_code'][0]!r})."
        )

    # Multi-period exports repeat a TMC once per active date range. Identical geometry
    # collapses; differing geometry for the same code cannot be resolved safely.
    distinct = df.unique(subset=list(TMC_REQUIRED_COLUMNS), keep="first", maintain_order=True)
    conflicts = distinct.filter(pl.col("tmc_code").is_duplicated())["tmc_code"].unique()
    if conflicts.len():
        raise ValueError(
            "TMC identification file lists conflicting geometry for TMC code(s): "
            + ", ".join(sorted(conflicts.to_list())[:10])
        )
    return distinct


def read_ritis_readings(path: Path | str) -> pl.DataFrame:
    """Read and type a RITIS readings CSV.

    Args:
        path: Path to the readings CSV.

    Returns:
        DataFrame with ``tmc_code`` and ``measurement_tstamp`` as text and Float64
        ``speed``, ``reference_speed``, ``confidence_score`` and ``cvalue``. Optional
        columns absent from the export are added as all-null.

    Raises:
        ValueError: If required columns are absent, a row lacks ``tmc_code`` or
            ``measurement_tstamp``, or a numeric value is unparseable.
    """
    df = _normalize_tmc_column(_read_csv_as_text(path))
    _require_columns(df, READING_REQUIRED_COLUMNS, "RITIS readings file")
    null_keys = {
        c: int(df[c].null_count()) for c in ("tmc_code", "measurement_tstamp") if df[c].null_count()
    }
    if null_keys:
        raise ValueError(
            f"RITIS readings file has rows without an identifier/timestamp: {null_keys}"
        )
    df = df.with_columns(
        pl.lit(None, dtype=pl.Utf8).alias(c)
        for c in READING_OPTIONAL_NUMERIC_COLUMNS
        if c not in df.columns
    )
    numeric = ("speed", *READING_OPTIONAL_NUMERIC_COLUMNS)
    df = _cast_numeric_strict(df, numeric, "RITIS readings file")
    return df.select(["tmc_code", "measurement_tstamp", *numeric])


def localize_ritis_timestamps(
    df: pl.DataFrame,
    source_timezone: str = DEFAULT_SOURCE_TIMEZONE,
) -> pl.DataFrame:
    """Convert ``measurement_tstamp`` text to a UTC ``timestamp_utc`` column.

    Timestamps carrying a UTC offset (``-04:00``, ``Z``) are converted directly. Naive
    wall-clock timestamps are localized to ``source_timezone``.

    In the repeated hour at the end of daylight saving time, a wall-clock time is
    ambiguous. RITIS exports each TMC chronologically, so the clock repeating or running
    *backwards*
    between consecutive rows of one TMC on one date marks the switch: rows before that
    jump are daylight time, rows after it standard time. When a TMC has ambiguous rows on
    a date but no backward jump (only one side of the repeated hour is present), the
    side cannot be known: those rows are dropped with a warning, never guessed. Pass the
    unfiltered export so null-speed rows still anchor the ordering. Because the result
    depends on file order, a TMC with readings in the repeated hour must be in time
    order: any other backward step in its rows raises, as does repeating the fall-back
    hour twice on one date.
    Wall-clock times that do not exist (spring-forward gap) raise.

    Args:
        df: Readings with ``tmc_code`` and ``measurement_tstamp`` (text), in file order.
        source_timezone: IANA zone of naive timestamps.

    Returns:
        ``df`` with ``timestamp_utc`` (``Datetime("ms", "UTC")``) added, minus any
        undeterminable fall-back rows.

    Raises:
        ValueError: If a timestamp is null, offset-aware and naive timestamps are mixed, a
            timestamp cannot be parsed, a wall-clock time does not exist, naive rows of a
            TMC with fall-back-hour readings are not in time order, or a (TMC, instant)
            pair repeats.
    """
    if df.is_empty():
        return df.with_columns(pl.lit(None, dtype=pl.Datetime("ms", "UTC")).alias("timestamp_utc"))
    n_null = int(df["measurement_tstamp"].null_count())
    if n_null:
        raise ValueError(f"RITIS readings have {n_null} row(s) without measurement_tstamp.")

    raw = pl.col("measurement_tstamp")
    has_offset = df.select(raw.str.contains(_OFFSET_PATTERN).alias("o"))["o"]
    n_offset = int(has_offset.sum())
    if 0 < n_offset < df.height:
        raise ValueError(
            f"RITIS readings mix offset-aware ({n_offset}) and naive "
            f"({df.height - n_offset}) timestamps."
        )
    try:
        if n_offset == df.height:
            out = df.with_columns(
                raw.str.to_datetime(time_zone="UTC", time_unit="ms", strict=True).alias(
                    "timestamp_utc"
                )
            )
        else:
            out = _localize_naive(df, source_timezone)
    except pl.exceptions.PolarsError as exc:
        raise ValueError(f"Could not parse RITIS measurement timestamps: {exc}") from exc

    dupes = out.filter(pl.struct("tmc_code", "timestamp_utc").is_duplicated())
    if dupes.height:
        raise ValueError(
            f"RITIS readings contain {dupes.height} rows sharing a (tmc_code, timestamp); "
            f"e.g. {dupes['tmc_code'][0]!r} at {dupes['timestamp_utc'][0]}."
        )
    return out


def _localize_naive(df: pl.DataFrame, source_timezone: str) -> pl.DataFrame:
    """Localize naive wall-clock timestamps, resolving the DST fall-back hour by file order."""
    naive = pl.col("measurement_tstamp").str.to_datetime(time_unit="ms", strict=True)
    work = (
        df.with_columns(__naive=naive)
        .with_columns(
            __early=pl.col("__naive").dt.replace_time_zone(
                source_timezone, ambiguous="earliest", non_existent="raise"
            ),
            __late=pl.col("__naive").dt.replace_time_zone(
                source_timezone, ambiguous="latest", non_existent="raise"
            ),
        )
        .with_columns(__ambiguous=pl.col("__early") != pl.col("__late"))
    )

    # In a time-ordered export the clock only repeats or runs backwards (file order,
    # per TMC) at the fall-back switch, where both rows lie in the repeated hour. For a
    # TMC with readings in that hour, any other backward step means the order cannot be
    # trusted for disambiguation: refuse, don't guess.
    step_back = (pl.col("__naive") <= pl.col("__naive").shift(1).over("tmc_code")).fill_null(False)
    prev_ambiguous = pl.col("__ambiguous").shift(1).over("tmc_code").fill_null(False)
    # The switch's two rows share a date; a step back across dates is disorder.
    same_date = (
        pl.col("__naive").dt.date() == pl.col("__naive").shift(1).over("tmc_code").dt.date()
    ).fill_null(False)
    work = work.with_columns(
        __step_back=step_back, __prev_amb=prev_ambiguous, __same_date=same_date
    ).with_columns(
        __jump=pl.col("__step_back")
        & pl.col("__ambiguous")
        & pl.col("__prev_amb")
        & pl.col("__same_date")
    )
    # Order only matters for TMCs with readings in the repeated hour.
    disordered = work.filter(
        pl.col("__step_back") & ~pl.col("__jump") & pl.col("__ambiguous").any().over("tmc_code")
    )
    if disordered.height:
        raise ValueError(
            f"RITIS export is not in time order per TMC ({disordered.height} backward "
            f"step(s), e.g. {disordered['tmc_code'][0]!r} at "
            f"{disordered['measurement_tstamp'][0]}); timestamps cannot be localized safely."
        )
    day = ["tmc_code", pl.col("__naive").dt.date()]
    work = work.with_columns(
        __post=pl.col("__jump").cast(pl.Int32).cum_sum().over(day) > 0,
        __has_jump=pl.col("__jump").any().over(day),
        __n_jumps=pl.col("__jump").sum().over(day),
    )
    multi = work.filter(pl.col("__n_jumps") > 1)
    if multi.height:
        raise ValueError(
            f"RITIS export repeats the DST fall-back hour more than once for TMC "
            f"{multi['tmc_code'][0]!r}; timestamps cannot be localized safely."
        )
    undeterminable = pl.col("__ambiguous") & ~pl.col("__has_jump")
    n_drop = int(work.select(undeterminable.sum()).item())
    if n_drop:
        logger.warning(
            "Dropped %d reading(s) in the DST fall-back hour whose side (daylight vs "
            "standard time) cannot be determined from the export order.",
            n_drop,
        )
    local = (
        pl.when(~pl.col("__ambiguous"))
        .then(pl.col("__early"))
        .when(pl.col("__post"))
        .then(pl.col("__late"))
        .otherwise(pl.col("__early"))
    )
    return (
        work.filter(~undeterminable)
        .with_columns(timestamp_utc=local.dt.convert_time_zone("UTC"))
        .drop(pl.selectors.starts_with("__"))
    )


def infer_native_resolution_minutes(df: pl.DataFrame) -> float | None:
    """Most common positive gap between consecutive readings of the same TMC, in minutes.

    Args:
        df: Readings with ``tmc_code`` and ``timestamp_utc``.

    Returns:
        The modal gap in minutes, or None if no TMC has two distinct timestamps.
    """
    gaps = (
        df.select("tmc_code", "timestamp_utc")
        .unique()
        .sort("tmc_code", "timestamp_utc")
        .select(
            (pl.col("timestamp_utc").diff().over("tmc_code").dt.total_seconds() / 60.0).alias("gap")
        )
        .filter(pl.col("gap") > 0)
    )
    if gaps.is_empty():
        return None
    modes = gaps["gap"].mode().sort()
    return float(modes[0])


def check_native_resolution(df: pl.DataFrame) -> float | None:
    """Refuse exports whose native resolution cannot be binned into 5-minute epochs.

    Returns:
        The inferred native resolution in minutes (None if undeterminable).

    Raises:
        ValueError: If the resolution is coarser than 5 minutes or does not divide it.
    """
    resolution = infer_native_resolution_minutes(df)
    if resolution is None:
        logger.warning("Could not infer RITIS export resolution (no TMC has two readings).")
        return None
    if resolution > TARGET_RESOLUTION_MINUTES or TARGET_RESOLUTION_MINUTES % resolution:
        raise ValueError(
            f"RITIS export resolution is {resolution:g} min; TF-020 needs 1- or 5-minute "
            f"data. Re-export at 5-minute (or finer, dividing 5) resolution."
        )
    return resolution


def _route_key(col: str) -> pl.Expr:
    """Normalize route labels: 'I-495', 'I 495', 'Interstate 495' -> 'I495'."""
    return (
        pl.col(col)
        .str.to_uppercase()
        .str.replace(r"^INTERSTATE", "I")
        .str.replace_all(r"[^A-Z0-9]", "")
    )


def _angle_diff_deg(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Smallest absolute difference between two compass bearings, in [0, 180]."""
    d = (a - b).abs() % 360.0
    return pl.min_horizontal(d, 360.0 - d)


def _along(x: pl.Expr, y: pl.Expr, e_col: str, n_col: str, h_col: str) -> pl.Expr:
    """Signed distance (m) of (x, y) ahead of a station along its compass heading."""
    h = pl.col(h_col).radians()
    return (x - pl.col(e_col)) * h.sin() + (y - pl.col(n_col)) * h.cos()


def _bearing_from(e_col: str, n_col: str, x: pl.Expr, y: pl.Expr) -> pl.Expr:
    """Compass bearing (deg) from a station to the point (x, y)."""
    return pl.arctan2(x - pl.col(e_col), y - pl.col(n_col)).degrees().mod(360.0)


def map_tmcs_to_stations(
    tmc_df: pl.DataFrame,
    stations_df: pl.DataFrame,
    *,
    snap_tolerance_m: float = DEFAULT_SNAP_TOLERANCE_M,
    heading_tolerance_deg: float = DEFAULT_HEADING_TOLERANCE_DEG,
    edge_window_m: float = DEFAULT_EDGE_WINDOW_M,
) -> pl.DataFrame:
    """Assign each canonical 100 m station to at most one TMC segment.

    Args:
        tmc_df: Output of :func:`read_ritis_tmc_identification`.
        stations_df: Canonical stations with ``STATION_REQUIRED_COLUMNS``
            (``easting``/``northing`` in EPSG:26918, chainage increasing with travel).
        snap_tolerance_m: Max distance from a TMC endpoint to its nearest station for the
            endpoint to count as inside the corridor.
        heading_tolerance_deg: Max difference between the TMC chord bearing and the
            station heading when an endpoint lies outside the corridor.
        edge_window_m: An endpoint outside the corridor must have its nearest station
            within this chainage distance of the matching corridor edge, and must also
            project past that edge station along its heading.

    A TMC with neither endpoint inside is assigned to the whole carriageway only when
    its start lies past the upstream edge, its end past the downstream edge, its chord
    is aligned with the first station's heading, and each endpoint lies within
    ``heading_tolerance_deg`` of the edge station's heading (behind the first station,
    ahead of the last). TMCs that touch a corridor but
    fail every rule are logged by code.

    Returns:
        ``STATION_MAP_SCHEMA`` frame, one row per covered station. When TMCs overlap,
        the one with the smallest total endpoint snap distance wins (ties: TMC code).

    Raises:
        ValueError: If required columns are absent or a tolerance is not positive.
    """
    _require_columns(stations_df, STATION_REQUIRED_COLUMNS, "Stations frame")
    _require_columns(tmc_df, TMC_REQUIRED_COLUMNS, "TMC identification frame")
    for name, value in (
        ("snap_tolerance_m", snap_tolerance_m),
        ("heading_tolerance_deg", heading_tolerance_deg),
        ("edge_window_m", edge_window_m),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")

    stations = stations_df.select(STATION_REQUIRED_COLUMNS).with_columns(
        route_key=_route_key("route")
    )
    tmcs = tmc_df.with_columns(route_key=_route_key("road")).filter(
        pl.col("route_key").is_in(stations["route_key"].unique().implode())
    )
    if tmcs.is_empty():
        logger.warning("No TMC in the export lies on a corridor route.")
        return pl.DataFrame(schema=STATION_MAP_SCHEMA)

    transformer = pyproj.Transformer.from_crs(CRS_WGS84, CRS_METRIC, always_xy=True)
    sx, sy = transformer.transform(
        tmcs["start_longitude"].to_numpy(), tmcs["start_latitude"].to_numpy()
    )
    ex, ey = transformer.transform(
        tmcs["end_longitude"].to_numpy(), tmcs["end_latitude"].to_numpy()
    )
    tmcs = tmcs.select("tmc_code", "route_key").with_columns(
        start_x=pl.Series(sx), start_y=pl.Series(sy), end_x=pl.Series(ex), end_y=pl.Series(ey)
    )
    tmcs = tmcs.with_columns(
        bearing=(
            pl.arctan2(pl.col("end_x") - pl.col("start_x"), pl.col("end_y") - pl.col("start_y"))
            .degrees()
            .mod(360.0)
        )
    )

    keys = ["tmc_code", "corridor_id", "direction"]
    # Corridor edges: first/last station position and heading per carriageway.
    chain_bounds = (
        stations.sort("chainage_m")
        .group_by("corridor_id", "direction")
        .agg(
            ch_min=pl.col("chainage_m").first(),
            ch_max=pl.col("chainage_m").last(),
            e_first=pl.col("easting").first(),
            n_first=pl.col("northing").first(),
            h_first=pl.col("heading_deg").first(),
            e_last=pl.col("easting").last(),
            n_last=pl.col("northing").last(),
            h_last=pl.col("heading_deg").last(),
        )
    )

    def nearest(endpoint: str) -> pl.DataFrame:
        """Nearest station per (TMC, corridor, direction) to one endpoint."""
        return (
            tmcs.select("tmc_code", "route_key", "bearing", x=f"{endpoint}_x", y=f"{endpoint}_y")
            .join(stations, on="route_key")
            .with_columns(
                dist=(
                    (pl.col("easting") - pl.col("x")) ** 2 + (pl.col("northing") - pl.col("y")) ** 2
                ).sqrt()
            )
            .sort([*keys, "dist", "chainage_m"])
            .group_by(keys, maintain_order=True)
            .first()
            .select(
                *keys,
                "bearing",
                pl.col("x").alias(f"{endpoint}_x"),
                pl.col("y").alias(f"{endpoint}_y"),
                pl.col("dist").alias(f"{endpoint}_dist"),
                pl.col("chainage_m").alias(f"{endpoint}_ch"),
                pl.col("heading_deg").alias(f"{endpoint}_hdg"),
            )
        )

    cand = (
        nearest("start")
        .join(nearest("end").drop("bearing"), on=keys)
        .join(chain_bounds, on=["corridor_id", "direction"])
    )

    start_in = pl.col("start_dist") <= snap_tolerance_m
    end_in = pl.col("end_dist") <= snap_tolerance_m
    start_aligned = _angle_diff_deg(pl.col("bearing"), pl.col("start_hdg")) <= heading_tolerance_deg
    end_aligned = _angle_diff_deg(pl.col("bearing"), pl.col("end_hdg")) <= heading_tolerance_deg
    # An endpoint outside the corridor must be *past* the matching edge: its nearest
    # station is near that edge AND it projects beyond the edge station along the
    # direction of travel (not merely off to the side of the corridor).
    start_past_upstream_edge = (pl.col("start_ch") <= pl.col("ch_min") + edge_window_m) & (
        _along(pl.col("start_x"), pl.col("start_y"), "e_first", "n_first", "h_first") < 0
    )
    end_past_downstream_edge = (pl.col("end_ch") >= pl.col("ch_max") - edge_window_m) & (
        _along(pl.col("end_x"), pl.col("end_y"), "e_last", "n_last", "h_last") > 0
    )
    first_aligned = _angle_diff_deg(pl.col("bearing"), pl.col("h_first")) <= heading_tolerance_deg
    # For a TMC longer than the corridor, each endpoint must also lie within the heading
    # cone of its edge station (ahead of the last, behind the first), which rules out a
    # parallel road kilometres to the side that happens to share the route label.
    start_in_cone = (
        _angle_diff_deg(
            _bearing_from("e_first", "n_first", pl.col("start_x"), pl.col("start_y")),
            (pl.col("h_first") + 180.0) % 360.0,
        )
        <= heading_tolerance_deg
    )
    end_in_cone = (
        _angle_diff_deg(
            _bearing_from("e_last", "n_last", pl.col("end_x"), pl.col("end_y")),
            pl.col("h_last"),
        )
        <= heading_tolerance_deg
    )

    valid = (
        (start_in & end_in & (pl.col("end_ch") > pl.col("start_ch")))
        | (start_in & ~end_in & start_aligned & end_past_downstream_edge)
        | (~start_in & end_in & end_aligned & start_past_upstream_edge)
        # TMC longer than the corridor at both ends.
        | (
            ~start_in
            & ~end_in
            & first_aligned
            & start_past_upstream_edge
            & end_past_downstream_edge
            & start_in_cone
            & end_in_cone
        )
    )
    near = cand.filter(start_in | end_in)["tmc_code"].unique()
    accepted = cand.filter(valid)["tmc_code"].unique()
    rejected_near = near.filter(~near.is_in(accepted.implode())).sort()
    if rejected_near.len():
        logger.warning(
            "%d TMC(s) touch a corridor but were not assigned (direction or edge checks "
            "failed): %s",
            rejected_near.len(),
            ", ".join(rejected_near.head(10).to_list()),
        )
    intervals = cand.filter(valid).select(
        *keys,
        lo=pl.when(start_in).then(pl.col("start_ch")).otherwise(float("-inf")),
        hi=pl.when(end_in).then(pl.col("end_ch")).otherwise(float("inf")),
        start_snap_m=pl.col("start_dist"),
        end_snap_m=pl.col("end_dist"),
        cost=pl.min_horizontal("start_dist", pl.lit(snap_tolerance_m))
        + pl.min_horizontal("end_dist", pl.lit(snap_tolerance_m)),
    )

    covered = (
        stations.select("segment_id", "corridor_id", "direction", "chainage_m")
        .join(intervals, on=["corridor_id", "direction"])
        .filter((pl.col("chainage_m") >= pl.col("lo")) & (pl.col("chainage_m") < pl.col("hi")))
    )
    n_overlap = covered.filter(pl.col("segment_id").is_duplicated())["segment_id"].n_unique()
    if n_overlap:
        logger.warning(
            "%d station(s) fall inside more than one TMC; keeping the best-snapped TMC.",
            n_overlap,
        )

    station_map = (
        covered.sort("segment_id", "cost", "tmc_code")
        .unique(subset="segment_id", keep="first", maintain_order=True)
        .select(
            "segment_id",
            pl.col("corridor_id").alias("corridor"),
            "direction",
            "chainage_m",
            "tmc_code",
            "start_snap_m",
            "end_snap_m",
        )
        .sort("corridor", "direction", "chainage_m")
        .cast(STATION_MAP_SCHEMA)
    )

    coverage = (
        stations.group_by("corridor_id", "direction")
        .agg(n_stations=pl.len())
        .join(
            station_map.group_by("corridor", "direction").agg(
                n_mapped=pl.len(), n_tmcs=pl.col("tmc_code").n_unique()
            ),
            left_on=["corridor_id", "direction"],
            right_on=["corridor", "direction"],
            how="left",
        )
        .sort("corridor_id", "direction")
    )
    for row in coverage.iter_rows(named=True):  # one log line per corridor-direction
        logger.info(
            "TMC coverage %s/%s: %d/%d stations across %d TMC(s).",
            row["corridor_id"],
            row["direction"],
            row["n_mapped"] or 0,
            row["n_stations"],
            row["n_tmcs"] or 0,
        )
    return station_map


def normalize_ritis_readings(
    readings: pl.DataFrame,
    station_map: pl.DataFrame,
    *,
    source_timezone: str = DEFAULT_SOURCE_TIMEZONE,
    include_historical_fill: bool = False,
) -> pl.DataFrame:
    """Turn typed RITIS readings into station-level telemetry rows.

    Args:
        readings: Output of :func:`read_ritis_readings`.
        station_map: Output of :func:`map_tmcs_to_stations`.
        source_timezone: IANA zone of naive ``measurement_tstamp`` values.
        include_historical_fill: Keep INRIX ``confidence_score == 10`` rows, which are
            historical averages rather than observations. Off by default.

    Returns:
        Unvalidated rows in ``TELEMETRY_POLARS_SCHEMA`` column order. ``volume_vph`` and
        ``occupancy_pct`` are null (probe data does not measure them); ``free_flow_speed_mph``
        is ``reference_speed``; ``confidence_score`` is ``cvalue / 100``.

    Raises:
        ValueError: On timestamp problems, an export coarser than 5 minutes, or a station
            map naming a corridor/direction outside the telemetry schema.
    """
    for col in ("corridor", "direction"):
        allowed = set(TELEMETRY_POLARS_SCHEMA[col].categories.to_list())  # type: ignore[attr-defined]
        unknown = sorted(set(station_map[col].unique().drop_nulls().to_list()) - allowed)
        if unknown:
            raise ValueError(f"Station map has {col} values outside the schema: {unknown}")

    # Timestamps and resolution are judged on the full export (file order, no gaps
    # introduced by filtering) before any row is dropped.
    readings = localize_ritis_timestamps(readings, source_timezone)
    resolution = check_native_resolution(readings)
    if resolution is not None:
        logger.info("RITIS export native resolution: %g min.", resolution)

    n_in = readings.height
    df = readings.filter(pl.col("speed").is_not_null())
    if df.height < n_in:
        logger.warning("Dropped %d RITIS reading(s) with no speed.", n_in - df.height)

    if not include_historical_fill:
        n_before = df.height
        df = df.filter(
            pl.col("confidence_score").is_null()
            | (pl.col("confidence_score") != INRIX_HISTORICAL_FILL_SCORE)
        )
        if df.height < n_before:
            logger.warning(
                "Dropped %d INRIX historical-fill reading(s) (confidence_score == 10).",
                n_before - df.height,
            )

    unmapped = df.filter(~pl.col("tmc_code").is_in(station_map["tmc_code"].unique().implode()))
    if unmapped.height:
        logger.info(
            "Ignored %d reading(s) from %d TMC(s) not mapped to any corridor station.",
            unmapped.height,
            unmapped["tmc_code"].n_unique(),
        )

    out = df.join(
        station_map.select("tmc_code", "segment_id", "corridor", "direction"), on="tmc_code"
    )
    return out.select(
        "segment_id",
        pl.col("corridor").cast(TELEMETRY_POLARS_SCHEMA["corridor"]),
        pl.col("direction").cast(TELEMETRY_POLARS_SCHEMA["direction"]),
        "timestamp_utc",
        pl.col("speed").alias("speed_mph"),
        pl.col("reference_speed").alias("free_flow_speed_mph"),
        pl.lit(None, dtype=pl.Float64).alias("volume_vph"),
        pl.lit(None, dtype=pl.Float64).alias("occupancy_pct"),
        (pl.col("cvalue") / 100.0).alias("confidence_score"),
    ).sort("segment_id", "timestamp_utc")


def find_ritis_export_files(export_dir: Path | str) -> tuple[Path, Path]:
    """Locate the TMC identification file and the single readings CSV in an export folder.

    Returns:
        ``(tmc_identification_path, readings_path)``.

    Raises:
        FileNotFoundError: If the folder or the identification file is missing.
        ValueError: If there is not exactly one readings CSV.
    """
    export_dir = Path(export_dir)
    if not export_dir.is_dir():
        raise FileNotFoundError(f"RITIS export folder not found: {export_dir}")
    csvs = sorted(p for p in export_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    tmc_files = [p for p in csvs if p.name.lower() == TMC_IDENTIFICATION_FILENAME.lower()]
    if not tmc_files:
        raise FileNotFoundError(f"{TMC_IDENTIFICATION_FILENAME} not found in {export_dir}")
    readings = [p for p in csvs if p not in tmc_files]
    if len(readings) != 1:
        raise ValueError(
            f"Expected exactly one readings CSV in {export_dir}, found {len(readings)}: "
            + ", ".join(p.name for p in readings)
        )
    return tmc_files[0], readings[0]


def ingest_ritis_export(
    tmc_path: Path | str,
    readings_path: Path | str,
    stations_df: pl.DataFrame,
    output_dir: Path | str,
    *,
    source_timezone: str = DEFAULT_SOURCE_TIMEZONE,
    include_historical_fill: bool = False,
    snap_tolerance_m: float = DEFAULT_SNAP_TOLERANCE_M,
    heading_tolerance_deg: float = DEFAULT_HEADING_TOLERANCE_DEG,
    edge_window_m: float = DEFAULT_EDGE_WINDOW_M,
    strict: bool = True,
    dry_run: bool = False,
    station_map_path: Path | str | None = None,
) -> RitisIngestResult:
    """Read a RITIS export, map it to stations, validate, bin to 5 minutes and store it.

    Args:
        tmc_path: ``TMC_Identification.csv``.
        readings_path: The readings CSV.
        stations_df: Canonical 100 m stations.
        output_dir: Lakehouse root (append-only Hive partitions).
        source_timezone: IANA zone of naive timestamps.
        include_historical_fill: See :func:`normalize_ritis_readings`.
        snap_tolerance_m: See :func:`map_tmcs_to_stations`.
        heading_tolerance_deg: See :func:`map_tmcs_to_stations`.
        edge_window_m: See :func:`map_tmcs_to_stations`.
        strict: Passed to ``validate_telemetry``.
        dry_run: Skip all writes.
        station_map_path: Optional Parquet path for the station -> TMC map.

    Returns:
        The aggregated telemetry and the station map.
    """
    tmc_df = read_ritis_tmc_identification(tmc_path)
    readings = read_ritis_readings(readings_path)
    logger.info("Read %d TMC(s) and %d reading(s).", tmc_df.height, readings.height)

    station_map = map_tmcs_to_stations(
        tmc_df,
        stations_df,
        snap_tolerance_m=snap_tolerance_m,
        heading_tolerance_deg=heading_tolerance_deg,
        edge_window_m=edge_window_m,
    )
    rows = normalize_ritis_readings(
        readings,
        station_map,
        source_timezone=source_timezone,
        include_historical_fill=include_historical_fill,
    )
    telemetry = aggregate_telemetry_5min(validate_telemetry(rows, strict=strict))

    if dry_run:
        logger.info("[dry-run] Skipped writing %d telemetry row(s).", telemetry.height)
    else:
        write_partitioned_telemetry(telemetry, output_dir)
        logger.info("Appended %d telemetry row(s) to %s.", telemetry.height, output_dir)
        if station_map_path is not None:
            station_map_path = Path(station_map_path)
            station_map_path.parent.mkdir(parents=True, exist_ok=True)
            station_map.write_parquet(station_map_path, compression="zstd")
            logger.info("Wrote station -> TMC map to %s.", station_map_path)

    return RitisIngestResult(telemetry=telemetry, station_map=station_map)
