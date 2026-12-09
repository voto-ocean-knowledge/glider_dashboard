"""Pure data-processing helpers operating on polars frames."""

from __future__ import annotations

import numpy as np
import polars as pl


def concat_missions(frames: list[pl.LazyFrame]) -> pl.LazyFrame:
    """Concatenate mission frames, keeping ``PROFILE_NUMBER`` unique.

    The profile numbers of every frame are offset by the last profile number
    of the previous frame, so they keep increasing monotonically across
    missions. Frames with differing columns are combined with
    ``how="diagonal_relaxed"`` (missing columns become null).
    """
    frames = list(frames)
    for index in range(1, len(frames)):
        offset = (
            frames[index - 1].select("PROFILE_NUMBER").last().collect()["PROFILE_NUMBER"].item()
        )
        frames[index] = frames[index].with_columns(pl.col("PROFILE_NUMBER") + offset)
    return pl.concat(frames, how="diagonal_relaxed")


def add_dive_column(df: pl.LazyFrame | pl.DataFrame):
    """Add a ``dives`` column: ``PROFILE_NUMBER`` for dives, +0.5 for climbs."""
    return df.with_columns(
        dives=pl.when(pl.col("PROFILE_DIRECTION") == 1)
        .then(pl.col("PROFILE_NUMBER"))
        .otherwise(pl.col("PROFILE_NUMBER") + 0.5)
    )


def mixed_layer_depth(
    frame: pl.LazyFrame | pl.DataFrame,
    variable: str,
    thresh: float,
    ref_depth: float,
) -> pl.DataFrame:
    """Mixed layer depth of every profile using a threshold criterion.

    The mixed layer ends at the shallowest depth below ``ref_depth`` where
    ``variable`` differs by more than ``thresh`` from its value at the
    observation closest to ``ref_depth``. Computed for all profiles at once.

    Parameters
    ----------
    frame : polars.LazyFrame or polars.DataFrame
        Observations with columns ``variable``, ``depth``, ``time`` and
        ``PROFILE_NUMBER``. Depth is positive downwards.
    variable : str
        Variable for the threshold criterion (e.g. temperature or density).
    thresh : float
        Difference to the reference value that marks the base of the mixed
        layer.
    ref_depth : float
        Reference depth (positive, in m).

    Returns
    -------
    polars.DataFrame
        One row per profile with columns ``mld`` (positive, NaN if no
        observation lies within 5 m of ``ref_depth`` or the threshold is never
        exceeded) and ``time`` (time of the first observation in the profile).
    """
    profile = "PROFILE_NUMBER"
    data = frame.lazy().select("time", "depth", profile, variable)
    starts = data.group_by(profile).agg(pl.col("time").min())

    valid = data.drop_nulls([variable, "depth"]).filter(
        pl.col(variable).is_not_nan() & pl.col("depth").is_not_nan()
    )
    distance = (pl.col("depth") - ref_depth).abs()
    reference = valid.group_by(profile).agg(
        ref_value=pl.col(variable).sort_by(distance).first(),
        ref_distance=distance.min(),
    )
    mld = (
        valid.join(reference, on=profile)
        .filter(
            (pl.col("ref_distance") <= 5)
            & (pl.col("depth") >= ref_depth)
            & ((pl.col(variable) - pl.col("ref_value")).abs() > thresh)
        )
        .group_by(profile)
        .agg(mld=pl.col("depth").min())
    )
    return (
        starts.join(mld, on=profile, how="left")
        .select(pl.col("mld").cast(pl.Float64).fill_null(np.nan), "time")
        .collect()
    )
