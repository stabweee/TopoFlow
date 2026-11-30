"""Clean-room tests for the RITIS / INRIX TMC export ingestion adapter.

Written from the public specification only. All inputs are synthetic: a straight
northbound I-295 chain of 20 stations (100 m spacing, due north in EPSG:26918) and a
parallel southbound chain 30 m east whose chainage runs south. TMC endpoints are built in
UTM and converted to lon/lat with pyproj so the adapter's EPSG:26918 geometry is exact.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from pyproj import Transformer

from topoflow.ingestion.ritis import (
    DEFAULT_EDGE_WINDOW_M,
    DEFAULT_HEADING_TOLERANCE_DEG,
    DEFAULT_SNAP_TOLERANCE_M,
    DEFAULT_SOURCE_TIMEZONE,
    INRIX_HISTORICAL_FILL_SCORE,
    STATION_MAP_SCHEMA,
    TARGET_RESOLUTION_MINUTES,
    TMC_IDENTIFICATION_FILENAME,
    RitisIngestResult,
    check_native_resolution,
    find_ritis_export_files,
    infer_native_resolution_minutes,
    ingest_ritis_export,
    localize_ritis_timestamps,
    map_tmcs_to_stations,
    normalize_ritis_readings,
    read_ritis_readings,
    read_ritis_tmc_identification,
)
from topoflow.ingestion.schemas import TELEMETRY_POLARS_SCHEMA
from topoflow.ingestion.traffic_telemetry import (
    SPEED_AGG_ARITHMETIC,
    TelemetryValidationError,
    read_partitioned_telemetry,
)

TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:26918", always_xy=True)
TO_LL = Transformer.from_crs("EPSG:26918", "EPSG:4326", always_xy=True)

E0 = 325_000.0
N0 = 4_300_000.0
N_STATIONS = 20
SPACING = 100.0
SB_OFFSET_E = 30.0
CORRIDOR = "i295_anacostia"
MAX_CH = SPACING * (N_STATIONS - 1)  # 1900 m


def _seg(direction: str, i: int) -> str:
    return f"{CORRIDOR}_{direction}_s{i:04d}"


def _stations() -> pl.DataFrame:
    """Twin carriageway: NB due north at E0, SB 30 m east with chainage running south."""
    rows: list[dict[str, object]] = []
    for i in range(N_STATIONS):
        rows.append(
            {
                "segment_id": _seg("northbound", i),
                "corridor_id": CORRIDOR,
                "direction": "northbound",
                "route": "I-295",
                "chainage_m": SPACING * i,
                "easting": E0,
                "northing": N0 + SPACING * i,
                "heading_deg": 0.0,
            }
        )
    for i in range(N_STATIONS):
        rows.append(
            {
                "segment_id": _seg("southbound", i),
                "corridor_id": CORRIDOR,
                "direction": "southbound",
                "route": "I-295",
                "chainage_m": SPACING * i,
                "easting": E0 + SB_OFFSET_E,
                "northing": N0 + MAX_CH - SPACING * i,
                "heading_deg": 180.0,
            }
        )
    return pl.DataFrame(rows)


def _stations_east_exit() -> pl.DataFrame:
    """Same chain, but the last NB station's heading turns east (90 deg)."""
    return _stations().with_columns(
        heading_deg=pl.when(
            (pl.col("direction") == "northbound") & (pl.col("chainage_m") == MAX_CH)
        )
        .then(pl.lit(90.0))
        .otherwise(pl.col("heading_deg"))
    )


def _ll(e: float, n: float) -> tuple[float, float]:
    """UTM (e, n) -> (lat, lon)."""
    lon, lat = TO_LL.transform(e, n)
    return lat, lon


def _tmc_row(
    code: str,
    start_en: tuple[float, float],
    end_en: tuple[float, float],
    road: str = "I-295",
    direction: str = "NORTHBOUND",
) -> dict[str, object]:
    s_lat, s_lon = _ll(*start_en)
    e_lat, e_lon = _ll(*end_en)
    return {
        "tmc_code": code,
        "road": road,
        "direction": direction,
        "start_latitude": s_lat,
        "start_longitude": s_lon,
        "end_latitude": e_lat,
        "end_longitude": e_lon,
    }


def _tmc_df(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "tmc_code": pl.Utf8,
            "road": pl.Utf8,
            "direction": pl.Utf8,
            "start_latitude": pl.Float64,
            "start_longitude": pl.Float64,
            "end_latitude": pl.Float64,
            "end_longitude": pl.Float64,
        },
    )


def _nb(ch: float, de: float = 0.0) -> tuple[float, float]:
    """Point on the NB carriageway at chainage ``ch`` (optionally offset east by ``de``)."""
    return (E0 + de, N0 + ch)


def _mapped(station_map: pl.DataFrame, code: str, direction: str = "northbound") -> list[float]:
    sub = station_map.filter((pl.col("tmc_code") == code) & (pl.col("direction") == direction))
    return sorted(sub["chainage_m"].to_list())


def _chs(lo: float, hi: float) -> list[float]:
    """Station chainages in [lo, hi)."""
    return [SPACING * i for i in range(N_STATIONS) if lo <= SPACING * i < hi]


# --------------------------------------------------------------------------- constants


def test_constants_match_spec() -> None:
    assert TMC_IDENTIFICATION_FILENAME == "TMC_Identification.csv"
    assert DEFAULT_SOURCE_TIMEZONE == "America/New_York"
    assert INRIX_HISTORICAL_FILL_SCORE == 10.0
    assert TARGET_RESOLUTION_MINUTES == 5
    assert DEFAULT_SNAP_TOLERANCE_M == 150.0
    assert DEFAULT_HEADING_TOLERANCE_DEG == 60.0
    assert DEFAULT_EDGE_WINDOW_M == 300.0
    assert (
        pl.Schema(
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
        == STATION_MAP_SCHEMA
    )


def test_ingest_result_is_frozen() -> None:
    res = RitisIngestResult(telemetry=pl.DataFrame(), station_map=pl.DataFrame())
    with pytest.raises(AttributeError):
        res.telemetry = pl.DataFrame()  # type: ignore[misc]


# --------------------------------------------------------------- TMC identification

TMC_HEADER = (
    " TMC ,Road,Direction,Intersection,start_latitude,start_longitude,"
    "end_latitude,end_longitude,miles\n"
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


class TestReadTmcIdentification:
    def test_reads_with_case_insensitive_headers_and_alias(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "TMC_Identification.csv",
            TMC_HEADER
            + "000+04567,I-295,NORTHBOUND,X St,38.85,-76.99,38.86,-76.98,0.7\n"
            + "110P04568,I-295,SOUTHBOUND,Y St,38.86,-76.98,38.85,-76.99,0.7\n",
        )
        df = read_ritis_tmc_identification(p)
        assert "tmc_code" in df.columns
        assert df.schema["tmc_code"] == pl.Utf8
        assert sorted(df["tmc_code"].to_list()) == ["000+04567", "110P04568"]
        for c in ("start_latitude", "start_longitude", "end_latitude", "end_longitude"):
            assert df.schema[c] == pl.Float64
        assert {"road", "direction"} <= set(df.columns)
        assert df.height == 2

    def test_leading_zero_numeric_like_code_preserved(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "t.csv",
            "tmc_code,road,direction,start_latitude,start_longitude,end_latitude,end_longitude\n"
            "0012345,I-295,N,38.85,-76.99,38.86,-76.98\n",
        )
        df = read_ritis_tmc_identification(p)
        assert df["tmc_code"].to_list() == ["0012345"]

    def test_exact_duplicates_collapse(self, tmp_path: Path) -> None:
        row = "110+04567,I-295,NORTHBOUND,X St,38.85,-76.99,38.86,-76.98,0.7\n"
        p = _write(tmp_path / "t.csv", TMC_HEADER + row + row)
        assert read_ritis_tmc_identification(p).height == 1

    def test_conflicting_geometry_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "t.csv",
            TMC_HEADER
            + "110+04567,I-295,NORTHBOUND,X St,38.85,-76.99,38.86,-76.98,0.7\n"
            + "110+04567,I-295,NORTHBOUND,X St,38.85,-76.99,38.87,-76.98,0.7\n",
        )
        with pytest.raises(ValueError):
            read_ritis_tmc_identification(p)

    def test_conflicting_road_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "t.csv",
            TMC_HEADER
            + "110+04567,I-295,NORTHBOUND,X St,38.85,-76.99,38.86,-76.98,0.7\n"
            + "110+04567,I-95,NORTHBOUND,X St,38.85,-76.99,38.86,-76.98,0.7\n",
        )
        with pytest.raises(ValueError):
            read_ritis_tmc_identification(p)

    def test_missing_required_column_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "t.csv",
            "tmc,road,direction,start_latitude,start_longitude,end_latitude\n"
            "110+04567,I-295,N,38.85,-76.99,38.86\n",
        )
        with pytest.raises(ValueError):
            read_ritis_tmc_identification(p)

    def test_null_required_cell_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "t.csv",
            TMC_HEADER + "110+04567,I-295,NORTHBOUND,X St,38.85,,38.86,-76.98,0.7\n",
        )
        with pytest.raises(ValueError):
            read_ritis_tmc_identification(p)

    def test_non_numeric_coordinate_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "t.csv",
            TMC_HEADER + "110+04567,I-295,NORTHBOUND,X St,38.85,abc,38.86,-76.98,0.7\n",
        )
        with pytest.raises(ValueError):
            read_ritis_tmc_identification(p)


# ------------------------------------------------------------------------- readings


class TestReadReadings:
    def test_output_columns_and_types(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "r.csv",
            "tmc,measurement_tstamp,speed,travel_time_seconds\n"
            "110+04567,2026-07-01 08:00:00,55.5,30.1\n"
            "110+04567,2026-07-01 08:01:00,,30.1\n",
        )
        df = read_ritis_readings(p)
        assert df.columns == [
            "tmc_code",
            "measurement_tstamp",
            "speed",
            "reference_speed",
            "confidence_score",
            "cvalue",
        ]
        assert df.schema["tmc_code"] == pl.Utf8
        assert df.schema["measurement_tstamp"] == pl.Utf8
        for c in ("speed", "reference_speed", "confidence_score", "cvalue"):
            assert df.schema[c] == pl.Float64
        assert df["tmc_code"].to_list() == ["110+04567", "110+04567"]
        assert df["speed"].to_list() == [55.5, None]
        assert df["reference_speed"].null_count() == 2
        assert df["cvalue"].null_count() == 2

    def test_optional_columns_read_when_present(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "r.csv",
            "tmc_code,measurement_tstamp,speed,reference_speed,confidence_score,cvalue\n"
            "110+04567,2026-07-01 08:00:00,55,60,30,95.5\n",
        )
        row = read_ritis_readings(p).row(0, named=True)
        assert row["reference_speed"] == 60.0
        assert row["confidence_score"] == 30.0
        assert row["cvalue"] == 95.5

    def test_missing_required_column_raises(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "r.csv", "tmc_code,speed\n110+04567,55\n")
        with pytest.raises(ValueError):
            read_ritis_readings(p)

    def test_non_numeric_speed_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "r.csv",
            "tmc_code,measurement_tstamp,speed\n110+04567,2026-07-01 08:00:00,fast\n",
        )
        with pytest.raises(ValueError):
            read_ritis_readings(p)

    def test_null_tmc_code_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "r.csv",
            "tmc_code,measurement_tstamp,speed\n"
            "110+04567,2026-07-01 08:00:00,55\n"
            ",2026-07-01 08:01:00,55\n",
        )
        with pytest.raises(ValueError):
            read_ritis_readings(p)

    def test_null_measurement_tstamp_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "r.csv",
            "tmc_code,measurement_tstamp,speed\n110+04567,2026-07-01 08:00:00,55\n110+04567,,55\n",
        )
        with pytest.raises(ValueError):
            read_ritis_readings(p)

    def test_non_numeric_cvalue_raises(self, tmp_path: Path) -> None:
        p = _write(
            tmp_path / "r.csv",
            "tmc_code,measurement_tstamp,speed,cvalue\n110+04567,2026-07-01 08:00:00,55,high\n",
        )
        with pytest.raises(ValueError):
            read_ritis_readings(p)


# ----------------------------------------------------------------- timestamps


def _ts_frame(codes: list[str], stamps: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {"tmc_code": codes, "measurement_tstamp": stamps},
        schema={"tmc_code": pl.Utf8, "measurement_tstamp": pl.Utf8},
    )


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class TestLocalizeTimestamps:
    def test_naive_summer_and_winter(self) -> None:
        df = localize_ritis_timestamps(
            _ts_frame(["A", "A"], ["2026-07-01 08:00:00", "2026-01-15 08:00:00"])
        )
        assert df.schema["timestamp_utc"] == pl.Datetime("ms", "UTC")
        assert df["timestamp_utc"].to_list() == [_utc(2026, 7, 1, 12), _utc(2026, 1, 15, 13)]

    def test_explicit_timezone_argument(self) -> None:
        df = localize_ritis_timestamps(
            _ts_frame(["A"], ["2026-07-01 08:00:00"]), source_timezone="UTC"
        )
        assert df["timestamp_utc"].to_list() == [_utc(2026, 7, 1, 8)]

    def test_offset_strings_converted_directly(self) -> None:
        df = localize_ritis_timestamps(
            _ts_frame(["A", "A"], ["2026-07-01 08:00:00-04:00", "2026-07-01T12:05:00Z"])
        )
        assert df["timestamp_utc"].to_list() == [_utc(2026, 7, 1, 12), _utc(2026, 7, 1, 12, 5)]

    def test_mixed_offset_and_naive_raises(self) -> None:
        with pytest.raises(ValueError):
            localize_ritis_timestamps(
                _ts_frame(["A", "A"], ["2026-07-01 08:00:00-04:00", "2026-07-01 08:05:00"])
            )

    def test_unparseable_raises(self) -> None:
        with pytest.raises(ValueError):
            localize_ritis_timestamps(_ts_frame(["A"], ["not a time"]))

    def test_dst_fall_back_first_is_edt_second_is_est(self) -> None:
        df = localize_ritis_timestamps(
            _ts_frame(
                ["A", "A", "B", "B"],
                [
                    "2026-11-01 01:30:00",
                    "2026-11-01 01:30:00",
                    "2026-11-01 01:30:00",
                    "2026-11-01 01:30:00",
                ],
            )
        )
        assert df["timestamp_utc"].to_list() == [
            _utc(2026, 11, 1, 5, 30),
            _utc(2026, 11, 1, 6, 30),
            _utc(2026, 11, 1, 5, 30),
            _utc(2026, 11, 1, 6, 30),
        ]

    def test_dst_fall_back_sequence_is_monotonic(self) -> None:
        stamps = [
            "2026-11-01 00:55:00",
            "2026-11-01 01:30:00",
            "2026-11-01 01:55:00",
            "2026-11-01 01:30:00",
            "2026-11-01 02:00:00",
        ]
        df = localize_ritis_timestamps(_ts_frame(["A"] * len(stamps), stamps))
        assert df["timestamp_utc"].to_list() == [
            _utc(2026, 11, 1, 4, 55),
            _utc(2026, 11, 1, 5, 30),
            _utc(2026, 11, 1, 5, 55),
            _utc(2026, 11, 1, 6, 30),
            _utc(2026, 11, 1, 7, 0),
        ]

    def test_dst_monotonic_ambiguous_row_is_dropped(self) -> None:
        df = localize_ritis_timestamps(
            _ts_frame(
                ["A"] * 3,
                ["2026-11-01 00:55:00", "2026-11-01 01:30:00", "2026-11-01 02:05:00"],
            )
        )
        assert df["timestamp_utc"].to_list() == [
            _utc(2026, 11, 1, 4, 55),
            _utc(2026, 11, 1, 7, 5),
        ]

    def test_dst_full_repeated_hour(self) -> None:
        hour = [f"2026-11-01 01:{m:02d}:00" for m in range(0, 60, 5)]
        stamps = ["2026-11-01 00:55:00", *hour, *hour, "2026-11-01 02:00:00"]
        df = localize_ritis_timestamps(_ts_frame(["A"] * len(stamps), stamps))
        expected = (
            [_utc(2026, 11, 1, 4, 55)]
            + [_utc(2026, 11, 1, 5, m) for m in range(0, 60, 5)]
            + [_utc(2026, 11, 1, 6, m) for m in range(0, 60, 5)]
            + [_utc(2026, 11, 1, 7, 0)]
        )
        assert df.height == len(stamps)
        assert df["timestamp_utc"].to_list() == expected

    def test_dst_jump_is_per_tmc(self) -> None:
        # A repeats 01:30 (resolvable); B passes 01:30 once, monotonically (dropped).
        codes = ["A", "B", "A", "B"]
        stamps = [
            "2026-11-01 01:30:00",
            "2026-11-01 01:30:00",
            "2026-11-01 01:30:00",
            "2026-11-01 02:30:00",
        ]
        df = localize_ritis_timestamps(_ts_frame(codes, stamps))
        got = sorted(zip(df["tmc_code"].to_list(), df["timestamp_utc"].to_list(), strict=True))
        assert got == [
            ("A", _utc(2026, 11, 1, 5, 30)),
            ("A", _utc(2026, 11, 1, 6, 30)),
            ("B", _utc(2026, 11, 1, 7, 30)),
        ]

    def test_dst_non_ambiguous_rows_never_dropped(self) -> None:
        stamps = ["2026-11-01 00:30:00", "2026-11-01 01:15:00", "2026-11-01 03:00:00"]
        df = localize_ritis_timestamps(_ts_frame(["A"] * 3, stamps))
        assert df["timestamp_utc"].to_list() == [
            _utc(2026, 11, 1, 4, 30),
            _utc(2026, 11, 1, 8, 0),
        ]

    def test_null_tstamp_raises(self) -> None:
        with pytest.raises(ValueError):
            localize_ritis_timestamps(_ts_frame(["A", "A"], ["2026-07-01 08:00:00", None]))

    def test_date_only_counts_as_naive(self) -> None:
        df = localize_ritis_timestamps(_ts_frame(["A", "A"], ["2026-07-01", "2026-07-01 08:00:00"]))
        assert df["timestamp_utc"].to_list() == [_utc(2026, 7, 1, 4), _utc(2026, 7, 1, 12)]

    def test_date_only_mixed_with_offset_raises(self) -> None:
        with pytest.raises(ValueError):
            localize_ritis_timestamps(
                _ts_frame(["A", "A"], ["2026-07-01", "2026-07-01 09:00:00-04:00"])
            )

    @pytest.mark.parametrize(
        "stamps",
        [
            # Backward step between two non-ambiguous rows.
            [
                "2026-11-01 00:30:00",
                "2026-11-01 00:20:00",
                "2026-11-01 01:30:00",
                "2026-11-01 01:35:00",
            ],
            # Backward step across dates (non-ambiguous previous row).
            ["2026-11-02 00:00:00", "2026-11-01 01:30:00", "2026-11-01 01:35:00"],
            # Backward step between two ambiguous rows on different dates (2025-11-02 is
            # also a fall-back date): disorder, not a switch.
            ["2026-11-01 01:30:00", "2026-11-01 01:30:00", "2025-11-02 01:30:00"],
        ],
        ids=["non_ambiguous_step", "cross_date_step", "ambiguous_cross_date_step"],
    )
    def test_dst_time_order_guard_raises(self, stamps: list[str]) -> None:
        with pytest.raises(ValueError, match="(?i)time order"):
            localize_ritis_timestamps(_ts_frame(["A"] * len(stamps), stamps))

    def test_dst_double_switch_same_date_raises(self) -> None:
        stamps = [
            "2026-11-01 01:30:00",
            "2026-11-01 01:30:00",
            "2026-11-01 01:30:00",
            "2026-11-01 01:31:00",
        ]
        with pytest.raises(ValueError):
            localize_ritis_timestamps(_ts_frame(["A"] * len(stamps), stamps))

    def test_dst_order_guard_only_for_tmcs_with_ambiguous_rows(self) -> None:
        codes = ["A", "A", "B", "B"]
        stamps = [
            "2026-11-02 00:00:00",
            "2026-11-01 00:30:00",
            "2026-11-01 01:30:00",
            "2026-11-01 01:30:00",
        ]
        df = localize_ritis_timestamps(_ts_frame(codes, stamps))
        got = sorted(zip(df["tmc_code"].to_list(), df["timestamp_utc"].to_list(), strict=True))
        assert got == [
            ("A", _utc(2026, 11, 1, 4, 30)),
            ("A", _utc(2026, 11, 2, 5, 0)),
            ("B", _utc(2026, 11, 1, 5, 30)),
            ("B", _utc(2026, 11, 1, 6, 30)),
        ]

    def test_nonexistent_spring_forward_raises(self) -> None:
        with pytest.raises(ValueError):
            localize_ritis_timestamps(_ts_frame(["A"], ["2026-03-08 02:30:00"]))

    def test_duplicate_instant_same_tmc_raises(self) -> None:
        with pytest.raises(ValueError):
            localize_ritis_timestamps(
                _ts_frame(["A", "A"], ["2026-07-01 08:00:00", "2026-07-01 08:00:00"])
            )

    def test_duplicate_instant_via_offset_raises(self) -> None:
        with pytest.raises(ValueError):
            localize_ritis_timestamps(
                _ts_frame(["A", "A"], ["2026-07-01 08:00:00-04:00", "2026-07-01 12:00:00+00:00"])
            )

    def test_same_wall_time_different_tmcs_ok(self) -> None:
        df = localize_ritis_timestamps(
            _ts_frame(["A", "B"], ["2026-07-01 08:00:00", "2026-07-01 08:00:00"])
        )
        assert df.height == 2

    def test_empty_input(self) -> None:
        df = localize_ritis_timestamps(_ts_frame([], []))
        assert df.height == 0
        assert df.schema["timestamp_utc"] == pl.Datetime("ms", "UTC")


# ---------------------------------------------------------------- resolution


def _res_frame(per_tmc: dict[str, list[int]]) -> pl.DataFrame:
    """Frame with timestamps at given minute offsets from 08:00 UTC per TMC."""
    codes: list[str] = []
    ts: list[datetime] = []
    for code, mins in per_tmc.items():
        for m in mins:
            codes.append(code)
            ts.append(datetime(2026, 7, 1, 8, tzinfo=UTC) + timedelta(minutes=m))
    return pl.DataFrame(
        {"tmc_code": codes, "timestamp_utc": ts},
        schema={"tmc_code": pl.Utf8, "timestamp_utc": pl.Datetime("ms", "UTC")},
    )


class TestResolution:
    def test_infer_one_minute(self) -> None:
        df = _res_frame({"A": [0, 1, 2, 3, 8], "B": [0, 1, 2]})
        assert infer_native_resolution_minutes(df) == pytest.approx(1.0)

    def test_infer_ignores_repeated_timestamps(self) -> None:
        df = _res_frame({"A": [0, 0, 5, 5, 10, 15]})
        assert infer_native_resolution_minutes(df) == pytest.approx(5.0)

    def test_infer_unsorted_input(self) -> None:
        df = _res_frame({"A": [10, 0, 5, 15]})
        assert infer_native_resolution_minutes(df) == pytest.approx(5.0)

    def test_infer_none_when_single_timestamps(self) -> None:
        df = _res_frame({"A": [0], "B": [5]})
        assert infer_native_resolution_minutes(df) is None
        assert check_native_resolution(df) is None

    def test_gaps_not_computed_across_tmcs(self) -> None:
        # Per TMC only one timestamp each -> undeterminable even though overall gap is 5.
        df = _res_frame({"A": [0], "B": [5], "C": [10]})
        assert infer_native_resolution_minutes(df) is None

    @pytest.mark.parametrize("step", [1, 5])
    def test_check_ok(self, step: int) -> None:
        df = _res_frame({"A": [0, step, 2 * step, 3 * step]})
        assert check_native_resolution(df) == pytest.approx(float(step))

    @pytest.mark.parametrize("step", [3, 15])
    def test_check_rejects(self, step: int) -> None:
        df = _res_frame({"A": [0, step, 2 * step, 3 * step]})
        with pytest.raises(ValueError):
            check_native_resolution(df)


# ------------------------------------------------------------------- mapping


class TestMapTmcsToStations:
    def test_consecutive_tmcs_half_open_and_open_ended(self) -> None:
        tmcs = _tmc_df(
            [
                _tmc_row("110+00001", _nb(0.0, -5.0), _nb(1000.0, -5.0)),
                # End 200 m beyond last station: unsnapped, near edge -> open to +inf.
                _tmc_row("110+00002", _nb(1000.0, -5.0), _nb(MAX_CH + 200.0)),
            ]
        )
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sm.schema == STATION_MAP_SCHEMA
        assert _mapped(sm, "110+00001") == _chs(0, 1000)
        assert _mapped(sm, "110+00002") == _chs(1000, 1e9)
        # Every NB station mapped exactly once; boundary station 1000 belongs downstream.
        nb = sm.filter(pl.col("direction") == "northbound")
        assert nb["segment_id"].n_unique() == nb.height == N_STATIONS
        boundary = nb.filter(pl.col("chainage_m") == 1000.0)
        assert boundary["tmc_code"].to_list() == ["110+00002"]
        # Snap distances.
        a = nb.filter(pl.col("tmc_code") == "110+00001").row(0, named=True)
        assert a["start_snap_m"] == pytest.approx(5.0, abs=0.5)
        assert a["end_snap_m"] == pytest.approx(5.0, abs=0.5)
        b = nb.filter(pl.col("tmc_code") == "110+00002").row(0, named=True)
        assert b["end_snap_m"] == pytest.approx(200.0, abs=0.5)
        assert set(sm["corridor"].to_list()) == {CORRIDOR}

    def test_segment_ids_match_stations(self) -> None:
        tmcs = _tmc_df([_tmc_row("A", _nb(0.0), _nb(500.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sorted(sm["segment_id"].to_list()) == [_seg("northbound", i) for i in range(5)]

    def test_twin_carriageway_not_assigned_to_opposite_direction(self) -> None:
        tmcs = _tmc_df([_tmc_row("A", _nb(200.0), _nb(1200.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert set(sm["direction"].to_list()) == {"northbound"}
        assert _mapped(sm, "A", "southbound") == []

    def test_southbound_tmc_maps_to_southbound(self) -> None:
        # Traced along SB stations (north to south), 30 m east of NB.
        start = (E0 + SB_OFFSET_E, N0 + MAX_CH - 300.0)  # SB chainage 300
        end = (E0 + SB_OFFSET_E, N0 + MAX_CH - 800.0)  # SB chainage 800
        tmcs = _tmc_df([_tmc_row("S", start, end, direction="SOUTHBOUND")])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert set(sm["direction"].to_list()) == {"southbound"}
        assert _mapped(sm, "S", "southbound") == _chs(300, 800)

    def test_only_end_inside_near_start_edge(self) -> None:
        tmcs = _tmc_df([_tmc_row("C", _nb(-200.0), _nb(500.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert _mapped(sm, "C") == _chs(-1e9, 500)

    def test_only_start_inside_but_not_near_edge(self) -> None:
        # End 400 m east of chainage 1000: unsnapped, nearest station not near max edge.
        tmcs = _tmc_df([_tmc_row("D", _nb(600.0), _nb(1000.0, 400.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sm.filter(pl.col("tmc_code") == "D").height == 0

    def test_only_start_inside_misaligned_chord_rejected(self) -> None:
        # Bearing ~79 deg and the end is lateral (not past the corridor end) -> rejected.
        tmcs = _tmc_df([_tmc_row("M", _nb(1700.0), _nb(1800.0, 500.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sm.filter(pl.col("tmc_code") == "M").height == 0

    def test_only_start_inside_aligned_chord_accepted(self) -> None:
        tmcs = _tmc_df([_tmc_row("K", _nb(1700.0), _nb(MAX_CH + 200.0, 50.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert _mapped(sm, "K") == _chs(1700, 1e9)
        assert _mapped(sm, "K", "southbound") == []

    def test_lateral_end_near_edge_not_assigned(self) -> None:
        # End 200 m east of chainage 1700: inside the edge window, aligned chord
        # (~12.5 deg), but it does not project past the last station.
        tmcs = _tmc_df([_tmc_row("L", _nb(800.0), _nb(1700.0, 200.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sm.filter(pl.col("tmc_code") == "L").height == 0

    def test_lateral_end_not_assigned_even_with_wide_tolerances(self) -> None:
        tmcs = _tmc_df([_tmc_row("M", _nb(1700.0), _nb(1800.0, 500.0))])
        sm = map_tmcs_to_stations(
            tmcs, _stations(), heading_tolerance_deg=90.0, edge_window_m=2000.0
        )
        assert sm.filter(pl.col("tmc_code") == "M").height == 0

    def test_heading_tolerance_parameter(self) -> None:
        # End 200 m past the last station and ~1100 m east: chord bearing ~70 deg.
        tmcs = _tmc_df([_tmc_row("H", _nb(1700.0), _nb(MAX_CH + 200.0, 1100.0))])
        default = map_tmcs_to_stations(tmcs, _stations())
        assert default.filter(pl.col("tmc_code") == "H").height == 0
        wide = map_tmcs_to_stations(tmcs, _stations(), heading_tolerance_deg=90.0)
        assert _mapped(wide, "H") == _chs(1700, 1e9)
        assert _mapped(wide, "H", "southbound") == []

    def test_neither_inside_spanning_whole_carriageway(self) -> None:
        tmcs = _tmc_df([_tmc_row("W", _nb(-500.0), _nb(MAX_CH + 500.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert _mapped(sm, "W") == _chs(-1e9, 1e9)
        assert _mapped(sm, "W", "southbound") == []
        row = sm.row(0, named=True)
        assert row["start_snap_m"] == pytest.approx(500.0, abs=0.5)
        assert row["end_snap_m"] == pytest.approx(500.0, abs=0.5)

    @pytest.mark.parametrize("edge_window_m", [DEFAULT_EDGE_WINDOW_M, 6000.0])
    def test_neither_inside_parallel_road_outside_cone(self, edge_window_m: float) -> None:
        # Aligned span 5000 m east (a parallel road with the same route label): endpoints
        # lie ~84 deg off the edge stations' headings, so it is not the NB carriageway.
        tmcs = _tmc_df([_tmc_row("P", _nb(-500.0, 5000.0), _nb(MAX_CH + 500.0, 5000.0))])
        sm = map_tmcs_to_stations(tmcs, _stations(), edge_window_m=edge_window_m)
        assert sm.filter(pl.col("tmc_code") == "P").height == 0

    def test_neither_inside_parallel_road_does_not_block_on_road_span(self) -> None:
        tmcs = _tmc_df(
            [
                _tmc_row("P", _nb(-500.0, 5000.0), _nb(MAX_CH + 500.0, 5000.0)),
                _tmc_row("W", _nb(-500.0), _nb(MAX_CH + 500.0)),
            ]
        )
        sm = map_tmcs_to_stations(tmcs, _stations(), edge_window_m=6000.0)
        assert _mapped(sm, "W") == _chs(-1e9, 1e9)
        assert _mapped(sm, "P") == []

    def test_neither_inside_spanning_reversed_not_on_northbound(self) -> None:
        # Spans the NB corridor but travels south: chord opposes the NB heading.
        # It does, however, span the SB carriageway (30 m east) in SB's direction of travel.
        tmcs = _tmc_df([_tmc_row("R", _nb(MAX_CH + 500.0), _nb(-500.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert _mapped(sm, "R") == []
        assert _mapped(sm, "R", "southbound") == _chs(-1e9, 1e9)

    def test_neither_endpoint_inside(self) -> None:
        tmcs = _tmc_df([_tmc_row("Z", _nb(0.0, -1000.0), _nb(1000.0, -1000.0))])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sm.height == 0
        assert sm.schema == STATION_MAP_SCHEMA

    def test_snap_tolerance_parameter(self) -> None:
        tmcs = _tmc_df([_tmc_row("T", _nb(0.0, -100.0), _nb(1000.0, -100.0))])
        assert _mapped(map_tmcs_to_stations(tmcs, _stations()), "T") == _chs(0, 1000)
        tight = map_tmcs_to_stations(tmcs, _stations(), snap_tolerance_m=50.0)
        assert tight.filter(pl.col("tmc_code") == "T").height == 0

    def test_edge_window_rejects_then_accepts(self) -> None:
        # On a straight chain any point past the end has the last station as its nearest,
        # so the window can only bite when the edge station's heading turns away from the
        # chain (here the last NB station's heading is 90 deg: the road exits east). The
        # end, 400 m east of chainage 1000, has nearest station 1000 (outside the default
        # 300 m window) yet projects past the last station along that heading.
        tmcs = _tmc_df([_tmc_row("D", _nb(600.0), _nb(1000.0, 400.0))])
        stations = _stations_east_exit()
        default = map_tmcs_to_stations(tmcs, stations)
        assert default.filter(pl.col("tmc_code") == "D").height == 0
        wide = map_tmcs_to_stations(tmcs, stations, edge_window_m=1500.0)
        assert _mapped(wide, "D") == _chs(600, 1e9)
        # With the true heading (0 deg) the same end is lateral -> still rejected.
        straight = map_tmcs_to_stations(tmcs, _stations(), edge_window_m=1500.0)
        assert straight.filter(pl.col("tmc_code") == "D").height == 0

    def test_edge_window_parameter(self) -> None:
        # Start inside at 600; end unsnapped beyond max edge -> its nearest station is 1900.
        # With a tiny edge window the nearest end station 1900 still qualifies (>= 1900-1).
        tmcs = _tmc_df([_tmc_row("E", _nb(1500.0), _nb(MAX_CH + 400.0))])
        assert _mapped(map_tmcs_to_stations(tmcs, _stations(), edge_window_m=1.0), "E") == _chs(
            1500, 1e9
        )
        # Only-end-inside variant: start beyond min edge.
        tmcs2 = _tmc_df([_tmc_row("F", _nb(-400.0), _nb(800.0))])
        assert _mapped(map_tmcs_to_stations(tmcs2, _stations(), edge_window_m=1.0), "F") == _chs(
            -1e9, 800
        )

    def test_overlap_smallest_snap_wins(self) -> None:
        tmcs = _tmc_df(
            [
                _tmc_row("110+00009", _nb(0.0, -40.0), _nb(1000.0, -40.0)),
                _tmc_row("110+00008", _nb(0.0, -10.0), _nb(1000.0, -10.0)),
            ]
        )
        sm = map_tmcs_to_stations(tmcs, _stations())
        nb = sm.filter(pl.col("direction") == "northbound")
        assert nb["segment_id"].n_unique() == nb.height
        assert set(nb["tmc_code"].to_list()) == {"110+00008"}

    def test_overlap_tie_broken_by_code(self) -> None:
        tmcs = _tmc_df(
            [
                _tmc_row("110+00002", _nb(0.0), _nb(1000.0)),
                _tmc_row("110+00001", _nb(0.0), _nb(1000.0)),
            ]
        )
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert set(sm["tmc_code"].to_list()) == {"110+00001"}
        assert sm.height == len(_chs(0, 1000))

    def test_road_normalization(self) -> None:
        tmcs = _tmc_df(
            [
                _tmc_row("A", _nb(0.0), _nb(300.0), road="I 295"),
                _tmc_row("B", _nb(300.0), _nb(600.0), road="Interstate 295"),
                _tmc_row("C", _nb(600.0), _nb(900.0), road="i-295"),
                _tmc_row("X", _nb(900.0), _nb(1200.0), road="I-295 Express"),
                _tmc_row("Y", _nb(1200.0), _nb(1500.0), road="MD-190"),
            ]
        )
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert set(sm["tmc_code"].to_list()) == {"A", "B", "C"}

    def test_no_tmc_on_route_returns_empty_schema(self) -> None:
        tmcs = _tmc_df([_tmc_row("Y", _nb(0.0), _nb(500.0), road="MD-190")])
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sm.height == 0
        assert sm.schema == STATION_MAP_SCHEMA

    def test_output_sorted(self) -> None:
        start = (E0 + SB_OFFSET_E, N0 + MAX_CH - 300.0)
        end = (E0 + SB_OFFSET_E, N0 + MAX_CH - 800.0)
        tmcs = _tmc_df(
            [
                _tmc_row("S", start, end),
                _tmc_row("B", _nb(500.0), _nb(1000.0)),
                _tmc_row("A", _nb(0.0), _nb(500.0)),
            ]
        )
        sm = map_tmcs_to_stations(tmcs, _stations())
        assert sm.equals(sm.sort(["corridor", "direction", "chainage_m"]))

    @pytest.mark.parametrize(
        "col",
        [
            "segment_id",
            "corridor_id",
            "direction",
            "route",
            "chainage_m",
            "easting",
            "northing",
            "heading_deg",
        ],
    )
    def test_missing_station_column_raises(self, col: str) -> None:
        tmcs = _tmc_df([_tmc_row("A", _nb(0.0), _nb(500.0))])
        with pytest.raises(ValueError):
            map_tmcs_to_stations(tmcs, _stations().drop(col))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"snap_tolerance_m": 0.0},
            {"heading_tolerance_deg": -1.0},
            {"edge_window_m": 0.0},
        ],
    )
    def test_nonpositive_tolerance_raises(self, kwargs: dict[str, float]) -> None:
        tmcs = _tmc_df([_tmc_row("A", _nb(0.0), _nb(500.0))])
        with pytest.raises(ValueError):
            map_tmcs_to_stations(tmcs, _stations(), **kwargs)


# --------------------------------------------------------------- normalization


def _station_map(code: str = "T1", chainages: tuple[float, ...] = (0.0, 100.0)) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "segment_id": [_seg("northbound", int(c // SPACING)) for c in chainages],
            "corridor": [CORRIDOR] * len(chainages),
            "direction": ["northbound"] * len(chainages),
            "chainage_m": list(chainages),
            "tmc_code": [code] * len(chainages),
            "start_snap_m": [1.0] * len(chainages),
            "end_snap_m": [1.0] * len(chainages),
        },
        schema=STATION_MAP_SCHEMA,
    )


def _readings(rows: list[tuple]) -> pl.DataFrame:
    """rows: (tmc_code, tstamp, speed, reference_speed, confidence_score, cvalue)."""
    return pl.DataFrame(
        rows,
        schema={
            "tmc_code": pl.Utf8,
            "measurement_tstamp": pl.Utf8,
            "speed": pl.Float64,
            "reference_speed": pl.Float64,
            "confidence_score": pl.Float64,
            "cvalue": pl.Float64,
        },
        orient="row",
    )


class TestNormalize:
    def test_schema_values_and_fan_out(self) -> None:
        r = _readings(
            [
                ("T1", "2026-07-01 08:00:00", 55.0, 62.0, 30.0, 90.0),
                ("T1", "2026-07-01 08:01:00", 50.0, 62.0, 30.0, None),
                ("UNMAPPED", "2026-07-01 08:00:00", 40.0, 62.0, 30.0, 90.0),
            ]
        )
        out = normalize_ritis_readings(r, _station_map())
        assert out.schema == TELEMETRY_POLARS_SCHEMA
        assert out.height == 4  # 2 readings x 2 stations
        assert out.equals(out.sort(["segment_id", "timestamp_utc"]))
        first = out.row(0, named=True)
        assert first["segment_id"] == _seg("northbound", 0)
        assert first["corridor"] == CORRIDOR
        assert first["direction"] == "northbound"
        assert first["timestamp_utc"] == _utc(2026, 7, 1, 12)
        assert first["speed_mph"] == 55.0
        assert first["free_flow_speed_mph"] == 62.0
        assert first["volume_vph"] is None
        assert first["occupancy_pct"] is None
        assert first["confidence_score"] == pytest.approx(0.9)
        second = out.row(1, named=True)
        assert second["timestamp_utc"] == _utc(2026, 7, 1, 12, 1)
        assert second["confidence_score"] is None
        assert out["volume_vph"].null_count() == out.height

    def test_drops_null_speed_and_historical_fill(self) -> None:
        r = _readings(
            [
                ("T1", "2026-07-01 08:00:00", None, 62.0, 30.0, 90.0),
                ("T1", "2026-07-01 08:01:00", 50.0, 62.0, 10.0, 90.0),
                ("T1", "2026-07-01 08:02:00", 51.0, 62.0, None, 90.0),
                ("T1", "2026-07-01 08:03:00", 52.0, 62.0, 20.0, 90.0),
            ]
        )
        sm = _station_map(chainages=(0.0,))
        out = normalize_ritis_readings(r, sm)
        assert sorted(out["speed_mph"].to_list()) == [51.0, 52.0]
        out_fill = normalize_ritis_readings(r, sm, include_historical_fill=True)
        assert sorted(out_fill["speed_mph"].to_list()) == [50.0, 51.0, 52.0]

    def test_source_timezone_argument(self) -> None:
        r = _readings([("T1", "2026-07-01 08:00:00", 55.0, 62.0, 30.0, 90.0)])
        out = normalize_ritis_readings(r, _station_map(chainages=(0.0,)), source_timezone="UTC")
        assert out["timestamp_utc"].to_list() == [_utc(2026, 7, 1, 8)]

    def test_rejects_fifteen_minute_data(self) -> None:
        r = _readings(
            [("T1", f"2026-07-01 08:{m:02d}:00", 55.0, 62.0, 30.0, 90.0) for m in (0, 15, 30, 45)]
        )
        with pytest.raises(ValueError):
            normalize_ritis_readings(r, _station_map())

    def test_resolution_checked_before_dropping_null_speeds(self) -> None:
        rows = [
            ("T1", f"2026-07-01 08:{m:02d}:00", 50.0 if m % 25 == 0 else None, 62.0, 30.0, 90.0)
            for m in range(0, 55, 5)
        ]
        out = normalize_ritis_readings(_readings(rows), _station_map(chainages=(0.0,)))
        assert out["timestamp_utc"].to_list() == [
            _utc(2026, 7, 1, 12, 0),
            _utc(2026, 7, 1, 12, 25),
            _utc(2026, 7, 1, 12, 50),
        ]

    def test_resolution_checked_before_dropping_historical_fill(self) -> None:
        rows = [
            ("T1", f"2026-07-01 08:{m:02d}:00", 50.0, 62.0, 30.0 if m % 25 == 0 else 10.0, 90.0)
            for m in range(0, 55, 5)
        ]
        out = normalize_ritis_readings(_readings(rows), _station_map(chainages=(0.0,)))
        assert out.height == 3

    def test_dst_resolved_on_full_readings(self) -> None:
        hour = [f"2026-11-01 01:{m:02d}:00" for m in range(0, 60, 5)]
        rows = [("T1", t, None if i == 6 else 50.0, 62.0, 30.0, 90.0) for i, t in enumerate(hour)]
        rows += [("T1", t, 40.0 if i == 6 else 50.0, 62.0, 30.0, 90.0) for i, t in enumerate(hour)]
        out = normalize_ritis_readings(_readings(rows), _station_map(chainages=(0.0,)))
        slow = out.filter(pl.col("speed_mph") == 40.0)
        assert slow["timestamp_utc"].to_list() == [_utc(2026, 11, 1, 6, 30)]
        assert _utc(2026, 11, 1, 5, 30) not in out["timestamp_utc"].to_list()
        assert out.height == 23

    @pytest.mark.parametrize(("col", "bad"), [("corridor", "i66_test"), ("direction", "eastbound")])
    def test_station_map_outside_enums_raises(self, col: str, bad: str) -> None:
        sm = _station_map().with_columns(pl.lit(bad).alias(col))
        r = _readings([("T1", "2026-07-01 08:00:00", 55.0, 62.0, 30.0, 90.0)])
        with pytest.raises(ValueError):
            normalize_ritis_readings(r, sm)

    def test_all_unmapped_yields_empty_schema(self) -> None:
        r = _readings([("ZZ", "2026-07-01 08:00:00", 55.0, 62.0, 30.0, 90.0)])
        out = normalize_ritis_readings(r, _station_map())
        assert out.height == 0
        assert out.schema == TELEMETRY_POLARS_SCHEMA


# ------------------------------------------------------------------ export dir


class TestFindExportFiles:
    def test_finds_pair_ignoring_non_csv(self, tmp_path: Path) -> None:
        (tmp_path / "tmc_identification.CSV").write_text("x\n")
        (tmp_path / "I295_readings.csv").write_text("x\n")
        (tmp_path / "Contents.txt").write_text("x\n")
        tmc, readings = find_ritis_export_files(tmp_path)
        assert tmc.name == "tmc_identification.CSV"
        assert readings.name == "I295_readings.csv"

    def test_missing_folder(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            find_ritis_export_files(tmp_path / "nope")

    def test_missing_identification(self, tmp_path: Path) -> None:
        (tmp_path / "readings.csv").write_text("x\n")
        with pytest.raises(FileNotFoundError):
            find_ritis_export_files(tmp_path)

    def test_no_readings_csv(self, tmp_path: Path) -> None:
        (tmp_path / "TMC_Identification.csv").write_text("x\n")
        (tmp_path / "Contents.txt").write_text("x\n")
        with pytest.raises(ValueError):
            find_ritis_export_files(tmp_path)

    def test_multiple_readings_csv(self, tmp_path: Path) -> None:
        (tmp_path / "TMC_Identification.csv").write_text("x\n")
        (tmp_path / "a.csv").write_text("x\n")
        (tmp_path / "b.csv").write_text("x\n")
        with pytest.raises(ValueError):
            find_ritis_export_files(tmp_path)


# ------------------------------------------------------------------ end to end


def _write_export(tmp_path: Path, reading_lines: list[str]) -> tuple[Path, Path]:
    s_lat, s_lon = _ll(*_nb(0.0))
    e_lat, e_lon = _ll(*_nb(200.0))
    tmc_path = _write(
        tmp_path / "TMC_Identification.csv",
        "tmc,road,direction,intersection,start_latitude,start_longitude,end_latitude,"
        "end_longitude,active_start_date\n"
        f"110+00001,I-295,NORTHBOUND,X,{s_lat},{s_lon},{e_lat},{e_lon},2026-01-01\n"
        f"110+00001,I-295,NORTHBOUND,X,{s_lat},{s_lon},{e_lat},{e_lon},2026-06-01\n",
    )
    readings_path = _write(
        tmp_path / "readings.csv",
        "tmc_code,measurement_tstamp,speed,reference_speed,confidence_score,cvalue,"
        "travel_time_seconds\n" + "".join(line + "\n" for line in reading_lines),
    )
    return tmc_path, readings_path


def _one_minute_lines(speeds: list[float], ref: float = 62.0) -> list[str]:
    return [
        f"110+00001,2026-07-01 08:{i:02d}:00,{s},{ref},30,90,10.0" for i, s in enumerate(speeds)
    ]


class TestIngestRitisExport:
    def test_one_minute_collapses_to_five_minute_and_writes(self, tmp_path: Path) -> None:
        speeds = [50.0, 52.0, 54.0, 56.0, 58.0, 40.0, 42.0, 44.0, 46.0, 48.0]
        tmc_path, readings_path = _write_export(tmp_path, _one_minute_lines(speeds))
        out_dir = tmp_path / "lake"
        sm_path = tmp_path / "maps" / "station_map.parquet"
        res = ingest_ritis_export(
            tmc_path, readings_path, _stations(), out_dir, station_map_path=sm_path
        )
        assert isinstance(res, RitisIngestResult)
        assert res.station_map.schema == STATION_MAP_SCHEMA
        assert sorted(res.station_map["chainage_m"].to_list()) == [0.0, 100.0]

        tel = res.telemetry
        assert tel.height == 4  # 2 stations x 2 epochs
        assert set(tel["n_raw_records"].to_list()) == {5}
        assert set(tel["speed_aggregation"].to_list()) == {SPEED_AGG_ARITHMETIC}
        s0 = tel.filter(pl.col("segment_id") == _seg("northbound", 0)).sort("timestamp_utc")
        assert s0["timestamp_utc"].to_list() == [_utc(2026, 7, 1, 12), _utc(2026, 7, 1, 12, 5)]
        assert s0["speed_mph"].to_list() == pytest.approx([54.0, 44.0])
        assert s0["volume_vph"].null_count() == 2
        assert s0["confidence_score"].to_list() == pytest.approx([0.9, 0.9])

        files = list(out_dir.glob("corridor=*/year=*/month=*/*.parquet"))
        assert len(files) == 1
        assert files[0].parent.parts[-3:] == (f"corridor={CORRIDOR}", "year=2026", "month=7")
        back = read_partitioned_telemetry(out_dir)
        assert back.height == 4
        assert sm_path.exists()
        assert pl.read_parquet(sm_path).height == 2

    def test_edge_window_passed_to_mapping(self, tmp_path: Path) -> None:
        s_lat, s_lon = _ll(*_nb(600.0))
        e_lat, e_lon = _ll(*_nb(1000.0, 400.0))
        tmc_path = _write(
            tmp_path / "TMC_Identification.csv",
            "tmc,road,direction,start_latitude,start_longitude,end_latitude,end_longitude\n"
            f"110+00001,I-295,NORTHBOUND,{s_lat},{s_lon},{e_lat},{e_lon}\n",
        )
        readings_path = _write(
            tmp_path / "readings.csv",
            "tmc_code,measurement_tstamp,speed,reference_speed,cvalue\n"
            "110+00001,2026-07-01 08:00:00,50,62,90\n",
        )
        res = ingest_ritis_export(
            tmc_path,
            readings_path,
            _stations_east_exit(),
            tmp_path / "lake",
            dry_run=True,
            edge_window_m=1500.0,
        )
        assert sorted(res.station_map["chainage_m"].to_list()) == _chs(600, 1e9)
        assert res.telemetry.height == len(_chs(600, 1e9))

    def test_dry_run_writes_nothing(self, tmp_path: Path) -> None:
        tmc_path, readings_path = _write_export(tmp_path, _one_minute_lines([50.0] * 5))
        out_dir = tmp_path / "lake"
        sm_path = tmp_path / "maps" / "station_map.parquet"
        res = ingest_ritis_export(
            tmc_path,
            readings_path,
            _stations(),
            out_dir,
            dry_run=True,
            station_map_path=sm_path,
        )
        assert res.telemetry.height == 2
        assert not sm_path.exists()
        assert not sm_path.parent.exists()
        assert not out_dir.exists() or not any(out_dir.rglob("*"))

    def test_strict_rejects_out_of_contract_speed(self, tmp_path: Path) -> None:
        tmc_path, readings_path = _write_export(
            tmp_path, _one_minute_lines([50.0, 150.0, 50.0, 50.0, 50.0])
        )
        with pytest.raises(TelemetryValidationError):
            ingest_ritis_export(tmc_path, readings_path, _stations(), tmp_path / "lake")

    def test_strict_rejects_bad_reference_speed(self, tmp_path: Path) -> None:
        tmc_path, readings_path = _write_export(tmp_path, _one_minute_lines([50.0] * 5, ref=20.0))
        with pytest.raises(TelemetryValidationError):
            ingest_ritis_export(
                tmc_path, readings_path, _stations(), tmp_path / "lake", dry_run=True
            )

    def test_lenient_drops_out_of_contract(self, tmp_path: Path) -> None:
        tmc_path, readings_path = _write_export(
            tmp_path, _one_minute_lines([50.0, 150.0, 52.0, 54.0, 56.0])
        )
        res = ingest_ritis_export(
            tmc_path, readings_path, _stations(), tmp_path / "lake", strict=False, dry_run=True
        )
        assert set(res.telemetry["n_raw_records"].to_list()) == {4}
        assert res.telemetry["speed_mph"].to_list() == pytest.approx([53.0, 53.0])
