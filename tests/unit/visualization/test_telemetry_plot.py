"""Clean-room tests for the station x time speed grid and heatmap (synthetic telemetry only)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from topoflow.ingestion.schemas import TELEMETRY_POLARS_SCHEMA
from topoflow.visualization.telemetry_plot import SpeedGrid, build_speed_grid, plot_speed_heatmap

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
T0 = datetime(2026, 7, 1, 12, tzinfo=UTC)
NB = ("i295_anacostia", "northbound")
SB = ("i295_anacostia", "southbound")
ALB = ("alb_i495", "inner_loop")


def _seg(corridor: str, direction: str, i: int) -> str:
    return f"{corridor}_{direction}_s{i:04d}"


def _stations(shuffle: bool = False) -> pl.DataFrame:
    rows = []
    for corridor, direction in (NB, SB, ALB):
        for i in range(6):
            rows.append(
                {
                    "segment_id": _seg(corridor, direction, i),
                    "corridor_id": corridor,
                    "direction": direction,
                    "chainage_m": 100.0 * i,
                }
            )
    df = pl.DataFrame(rows)
    return df.reverse() if shuffle else df


def _speed(i: int, k: int) -> float:
    return 30.0 + 5.0 * i + k


def _telemetry(pairs: list[tuple[str, str]], time_unit: str = "ms") -> pl.DataFrame:
    """Stations 0..2 observed at 4 epochs (T0 + 0/5/10/15 min); stations 3..5 unobserved."""
    rows = []
    for corridor, direction in pairs:
        for i in range(3):
            for k in range(4):
                rows.append(
                    {
                        "segment_id": _seg(corridor, direction, i),
                        "corridor": corridor,
                        "direction": direction,
                        "timestamp_utc": T0 + timedelta(minutes=5 * k),
                        "speed_mph": _speed(i, k),
                    }
                )
    return pl.DataFrame(rows).with_columns(
        pl.col("timestamp_utc").cast(pl.Datetime(time_unit, "UTC"))
    )


def _assert_png(path: Path) -> None:
    assert path.exists()
    assert path.stat().st_size > 0
    assert path.read_bytes()[:8] == PNG_MAGIC


# ------------------------------------------------------------------ build_speed_grid


class TestBuildSpeedGrid:
    def test_speed_grid_is_frozen_dataclass(self) -> None:
        g = build_speed_grid(_telemetry([NB]), _stations(), *NB)
        assert isinstance(g, SpeedGrid)
        assert dataclasses.is_dataclass(g)
        with pytest.raises(dataclasses.FrozenInstanceError):
            g.values = np.zeros(1)  # type: ignore[misc]

    @pytest.mark.parametrize("time_unit", ["ms", "us"])
    def test_orientation_values_and_unobserved_rows(self, time_unit: str) -> None:
        g = build_speed_grid(_telemetry([NB], time_unit), _stations(shuffle=True), *NB)
        assert isinstance(g.values, np.ndarray)
        assert g.values.shape == (6, 4)
        assert g.chainage_m.to_list() == [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]
        assert g.epochs.dtype == pl.Datetime("ms", "UTC")
        assert g.epochs.to_list() == [T0 + timedelta(minutes=5 * k) for k in range(4)]
        for i in range(3):
            for k in range(4):
                assert g.values[i, k] == pytest.approx(_speed(i, k))
        # Row i is chainage i (not reversed); column j is epoch j.
        assert g.values[2, 0] == pytest.approx(40.0)
        assert g.values[0, 3] == pytest.approx(33.0)
        # Stations with no telemetry are all-NaN rows.
        assert np.isnan(g.values[3:, :]).all()
        assert not np.isnan(g.values[:3, :]).any()

    def test_missing_reading_is_nan(self) -> None:
        tel = _telemetry([NB]).filter(
            ~(
                (pl.col("segment_id") == _seg(*NB, 1))
                & (pl.col("timestamp_utc") == T0 + timedelta(minutes=10))
            )
        )
        g = build_speed_grid(tel, _stations(), *NB)
        assert np.isnan(g.values[1, 2])
        assert g.values[1, 1] == pytest.approx(_speed(1, 1))
        assert g.values[1, 3] == pytest.approx(_speed(1, 3))
        assert int(np.isnan(g.values[:3, :]).sum()) == 1

    def test_default_epochs_span_all_telemetry_contiguously(self) -> None:
        # Another carriageway extends the time range; a gap at +20 min must still be a column.
        extra = pl.DataFrame(
            {
                "segment_id": [_seg(*ALB, 0)],
                "corridor": [ALB[0]],
                "direction": [ALB[1]],
                "timestamp_utc": [T0 + timedelta(minutes=30)],
                "speed_mph": [55.0],
            }
        ).with_columns(pl.col("timestamp_utc").cast(pl.Datetime("ms", "UTC")))
        tel = pl.concat([_telemetry([NB]), extra])
        g = build_speed_grid(tel, _stations(), *NB)
        assert g.values.shape == (6, 7)
        assert g.epochs.to_list() == [T0 + timedelta(minutes=5 * k) for k in range(7)]
        assert np.isnan(g.values[:, 4:]).all()
        assert g.values[0, 0] == pytest.approx(_speed(0, 0))

    def test_explicit_epochs(self) -> None:
        epochs = pl.Series(
            "epochs",
            [T0 + timedelta(minutes=5), T0 + timedelta(minutes=15), T0 + timedelta(minutes=20)],
            dtype=pl.Datetime("ms", "UTC"),
        )
        g = build_speed_grid(_telemetry([NB]), _stations(), *NB, epochs=epochs)
        assert g.values.shape == (6, 3)
        assert g.values[0, 0] == pytest.approx(_speed(0, 1))
        assert g.values[2, 1] == pytest.approx(_speed(2, 3))
        assert np.isnan(g.values[:, 2]).all()

    def test_carriageway_without_telemetry_is_all_nan(self) -> None:
        g = build_speed_grid(_telemetry([NB]), _stations(), *SB)
        assert g.values.shape == (6, 4)
        assert np.isnan(g.values).all()

    def test_only_selected_carriageway_used(self) -> None:
        tel = _telemetry([NB, SB]).with_columns(
            pl.when(pl.col("direction") == "southbound")
            .then(pl.lit(99.0))
            .otherwise(pl.col("speed_mph"))
            .alias("speed_mph")
        )
        g = build_speed_grid(tel, _stations(), *NB)
        assert np.nanmax(g.values) < 99.0

    def test_enum_typed_telemetry_accepted(self) -> None:
        tel = _telemetry([NB]).with_columns(
            pl.col("corridor").cast(TELEMETRY_POLARS_SCHEMA["corridor"]),
            pl.col("direction").cast(TELEMETRY_POLARS_SCHEMA["direction"]),
        )
        g = build_speed_grid(tel, _stations(), *NB)
        assert g.values[0, 0] == pytest.approx(_speed(0, 0))

    def test_no_stations_for_carriageway_raises(self) -> None:
        with pytest.raises(ValueError):
            build_speed_grid(_telemetry([NB]), _stations(), "i95_lorton_woodbridge", "northbound")


# ----------------------------------------------------------- shared input errors


def _call_grid(tel: pl.DataFrame, tmp_path: Path) -> object:
    return build_speed_grid(tel, _stations(), *NB)


def _call_plot(tel: pl.DataFrame, tmp_path: Path) -> object:
    return plot_speed_heatmap(tel, _stations(), tmp_path / "x.png", dpi=50)


def _empty(tel: pl.DataFrame) -> pl.DataFrame:
    return tel.clear()


def _unknown_segment(tel: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([tel, tel.head(1).with_columns(segment_id=pl.lit(_seg(*NB, 9999)))])


def _duplicate(tel: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([tel, tel.head(1).with_columns(speed_mph=pl.lit(10.0))])


def _off_boundary(tel: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(
        [
            tel,
            tel.head(1).with_columns(
                timestamp_utc=pl.lit(T0 + timedelta(minutes=22), dtype=pl.Datetime("ms", "UTC"))
            ),
        ]
    )


@pytest.mark.parametrize("call", [_call_grid, _call_plot], ids=["grid", "plot"])
@pytest.mark.parametrize(
    "corrupt",
    [_empty, _unknown_segment, _duplicate, _off_boundary],
    ids=["empty", "unknown_segment", "duplicate", "off_boundary"],
)
def test_invalid_telemetry_raises(
    call: Callable[[pl.DataFrame, Path], object],
    corrupt: Callable[[pl.DataFrame], pl.DataFrame],
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        call(corrupt(_telemetry([NB])), tmp_path)
    assert not (tmp_path / "x.png").exists()


# ---------------------------------------------------------------------- heatmap


@pytest.mark.parametrize("time_unit", ["ms", "us"])
def test_writes_png_and_creates_parents(tmp_path: Path, time_unit: str) -> None:
    out = tmp_path / "a" / "b" / "heatmap.png"
    result = plot_speed_heatmap(_telemetry([NB], time_unit=time_unit), _stations(), out, dpi=50)
    assert Path(result) == out
    _assert_png(out)


def test_multiple_corridor_directions(tmp_path: Path) -> None:
    out = tmp_path / "multi.png"
    result = plot_speed_heatmap(
        _telemetry([NB, SB, ALB]), _stations(), out, title="Synthetic", dpi=50
    )
    _assert_png(Path(result))


def test_enum_typed_telemetry_plotted(tmp_path: Path) -> None:
    tel = _telemetry([ALB]).with_columns(
        pl.col("corridor").cast(TELEMETRY_POLARS_SCHEMA["corridor"]),
        pl.col("direction").cast(TELEMETRY_POLARS_SCHEMA["direction"]),
    )
    out = tmp_path / "enum.png"
    _assert_png(Path(plot_speed_heatmap(tel, _stations(), out, dpi=50)))
