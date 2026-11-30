"""Space-time speed heatmap for ingested 5-minute telemetry (TF-020 visual check).

One panel per corridor-direction: x = time (UTC, 5-minute epochs), y = chainage (km,
increasing in the direction of travel), colour = speed on a single-hue sequential ramp
(light = slow, dark = fast). Epochs without a reading are drawn in neutral gray and
listed in the legend, so missing data is never confused with slow traffic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import Colormap, LinearSegmentedColormap
from matplotlib.image import AxesImage
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)

# Sequential blue ramp, light -> dark (dataviz reference palette steps 100..700).
_SPEED_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
_NO_DATA_COLOR = "#a8a8a3"
_SPEED_RANGE_MPH = (0.0, 75.0)
_EPOCH = timedelta(minutes=5)


def _speed_cmap() -> Colormap:
    cmap = LinearSegmentedColormap.from_list("topoflow_speed", _SPEED_RAMP)
    return cmap.with_extremes(bad=_NO_DATA_COLOR)


def _prepare_speed_frame(telemetry: pl.DataFrame, stations: pl.DataFrame) -> pl.DataFrame:
    """Validate plot input and attach station chainage.

    Raises:
        ValueError: On empty telemetry, unknown segments, duplicate (segment, epoch) rows,
            or timestamps not on a 5-minute boundary.
    """
    if telemetry.is_empty():
        raise ValueError("No telemetry to plot.")
    df = telemetry.select(
        "segment_id",
        pl.col("corridor").cast(pl.Utf8),
        pl.col("direction").cast(pl.Utf8),
        pl.col("timestamp_utc").dt.convert_time_zone("UTC").dt.cast_time_unit("ms"),
        "speed_mph",
    ).join(stations.select("segment_id", "chainage_m"), on="segment_id", how="left")
    unknown = df.filter(pl.col("chainage_m").is_null())["segment_id"].unique()
    if unknown.len():
        raise ValueError(f"Segments missing from stations table: {unknown.to_list()[:5]}")
    n_dupes = df.select(pl.struct("segment_id", "timestamp_utc").is_duplicated().sum()).item()
    if n_dupes:
        raise ValueError(
            f"{n_dupes} telemetry rows share a (segment_id, timestamp_utc); de-duplicate "
            "(e.g. read_partitioned_telemetry) before plotting."
        )
    off_grid = df.filter(pl.col("timestamp_utc") != pl.col("timestamp_utc").dt.truncate("5m"))
    if off_grid.height:
        raise ValueError(
            f"{off_grid.height} timestamp(s) are not on a 5-minute boundary "
            f"(e.g. {off_grid['timestamp_utc'][0]}); aggregate to 5-minute epochs first."
        )
    return df


def _epoch_axis(df: pl.DataFrame) -> pl.Series:
    t_min: datetime = df["timestamp_utc"].min()  # type: ignore[assignment]
    t_max: datetime = df["timestamp_utc"].max()  # type: ignore[assignment]
    return pl.datetime_range(
        t_min, t_max, interval="5m", eager=True, time_unit="ms", time_zone="UTC"
    )


@dataclass(frozen=True)
class SpeedGrid:
    """Speed matrix for one corridor-direction.

    Attributes:
        values: ``(len(chainage_m), len(epochs))`` array; row i = ``chainage_m[i]``
            (ascending), column j = ``epochs[j]``; NaN where no reading exists.
        chainage_m: Every station chainage of the carriageway, ascending.
        epochs: Contiguous 5-minute UTC epochs from the first to the last reading.
    """

    values: np.ndarray
    chainage_m: pl.Series
    epochs: pl.Series


def build_speed_grid(
    telemetry: pl.DataFrame,
    stations: pl.DataFrame,
    corridor: str,
    direction: str,
    epochs: pl.Series | None = None,
) -> SpeedGrid:
    """Build the station x epoch speed matrix for one corridor-direction.

    Args:
        telemetry: 5-minute telemetry (``segment_id``, ``corridor``, ``direction``,
            ``timestamp_utc``, ``speed_mph``).
        stations: Station table (``segment_id``, ``corridor_id``, ``direction``,
            ``chainage_m``). Every station of the carriageway gets a row, observed or not.
        corridor: Corridor id.
        direction: Travel direction.
        epochs: Column axis; defaults to the 5-minute span of all ``telemetry``.

    Returns:
        The :class:`SpeedGrid`.

    Raises:
        ValueError: As :func:`plot_speed_heatmap`, or if the carriageway has no stations.
    """
    df = _prepare_speed_frame(telemetry, stations)
    return _speed_grid(
        df, stations, corridor, direction, _epoch_axis(df) if epochs is None else epochs
    )


def _speed_grid(
    df: pl.DataFrame,
    stations: pl.DataFrame,
    corridor: str,
    direction: str,
    epochs: pl.Series,
) -> SpeedGrid:
    """Grid builder on an already validated frame from ``_prepare_speed_frame``."""
    chain = (
        stations.filter((pl.col("corridor_id") == corridor) & (pl.col("direction") == direction))
        .select(pl.col("chainage_m").cast(pl.Float64))
        .unique()
        .sort("chainage_m")["chainage_m"]
    )
    if chain.is_empty():
        raise ValueError(f"No stations for {corridor}/{direction}.")
    part = df.filter((pl.col("corridor") == corridor) & (pl.col("direction") == direction))
    grid = (
        pl.DataFrame({"chainage_m": chain})
        .join(pl.DataFrame({"timestamp_utc": epochs}), how="cross")
        .join(
            part.select(pl.col("chainage_m").cast(pl.Float64), "timestamp_utc", "speed_mph"),
            on=["chainage_m", "timestamp_utc"],
            how="left",
        )
        .sort("chainage_m", "timestamp_utc")
    )
    values = grid["speed_mph"].cast(pl.Float64).to_numpy().reshape(chain.len(), epochs.len())
    return SpeedGrid(values=values, chainage_m=chain, epochs=epochs)


def plot_speed_heatmap(
    telemetry: pl.DataFrame,
    stations: pl.DataFrame,
    output_path: Path | str,
    *,
    title: str = "5-minute speed by station and time",
    dpi: int = 200,
) -> Path:
    """Render a space-time speed heatmap per corridor-direction and save it as PNG.

    Args:
        telemetry: 5-minute telemetry with ``segment_id``, ``corridor``, ``direction``,
            ``timestamp_utc`` and ``speed_mph``, one row per (segment, epoch).
        stations: Station table with ``segment_id``, ``corridor_id``, ``direction`` and
            ``chainage_m`` (every station is drawn, observed or not).
        output_path: Destination PNG path (parent folders are created).
        title: Figure title.
        dpi: Output resolution.

    Returns:
        The saved PNG path.

    Raises:
        ValueError: If ``telemetry`` is empty, a segment is missing from ``stations``,
            a (segment, timestamp) repeats, or a timestamp is not on a 5-minute boundary.
    """
    df = _prepare_speed_frame(telemetry, stations)
    groups = df.select("corridor", "direction").unique().sort("corridor", "direction").rows()
    epochs = _epoch_axis(df)
    t_min: datetime = epochs[0]
    t_max: datetime = epochs[-1]

    fig, axes = plt.subplots(
        len(groups), 1, figsize=(12, 2.4 * len(groups) + 1.2), squeeze=False, sharex=True
    )
    cmap = _speed_cmap()
    image: AxesImage | None = None
    for ax, (corridor, direction) in zip(axes[:, 0], groups, strict=True):
        speed_grid = _speed_grid(df, stations, corridor, direction, epochs)
        values = speed_grid.values
        ch_min = float(speed_grid.chainage_m[0])
        ch_max = float(speed_grid.chainage_m[-1])
        image = ax.imshow(
            np.ma.masked_invalid(values),
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap=cmap,
            vmin=_SPEED_RANGE_MPH[0],
            vmax=_SPEED_RANGE_MPH[1],
            extent=(
                mdates.date2num(t_min),
                mdates.date2num(t_max + _EPOCH),
                ch_min / 1000.0,
                (ch_max + 100.0) / 1000.0,
            ),
        )
        coverage = 100.0 * np.isfinite(values).mean()
        ax.set_title(
            f"{corridor} · {direction}  ({coverage:.0f}% of station-epochs observed)",
            fontsize=9,
            loc="left",
            color="#3a3a38",
        )
        ax.set_ylabel("Chainage (km)", fontsize=8, color="#5c5c58")
        ax.tick_params(labelsize=7, colors="#5c5c58")
        for spine in ax.spines.values():
            spine.set_color("#d4d4cf")
        ax.xaxis_date()

    axes[-1, 0].set_xlabel("Time (UTC)", fontsize=8, color="#5c5c58")
    fig.autofmt_xdate()
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color="#1f1f1d")
    assert image is not None  # at least one group exists (telemetry is non-empty)
    cbar = fig.colorbar(image, ax=axes[:, 0].tolist(), fraction=0.025, pad=0.01)
    cbar.set_label("Speed (mph)", fontsize=8, color="#5c5c58")
    cbar.ax.tick_params(labelsize=7, colors="#5c5c58")
    fig.legend(
        handles=[Patch(facecolor=_NO_DATA_COLOR, label="No reading")],
        loc="upper right",
        fontsize=7,
        frameon=False,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved speed heatmap to %s", output_path)
    return output_path
