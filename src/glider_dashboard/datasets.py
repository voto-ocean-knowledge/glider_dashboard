"""ERDDAP dataset tables and mission selection.

VOTO publishes one *mission* in up to two versions as OceanGliders (OG1)
files: a real-time dataset (``<glider>_<start>_R``) and, once processed, a
higher resolution delayed-mode dataset (``<glider>_<start>_D``), for example
``sea044_20250610T1408_R`` and ``sea044_20250610T1408_D``. The ``meta_og1``
table lists both files of every mission. Missions are identified by their
real-time ID throughout the dashboard (by the delayed-mode ID for the few
missions without a real-time file); the data actually loaded is the
delayed-mode version when it exists, see :func:`preferred_dataset_id`.

Nothing in this module touches the network at import time.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import pandas as pd

from .config import Config, GdacConfig, SelectionConfig

logger = logging.getLogger(__name__)

TIME_START = "time_coverage_start (UTC)"
TIME_END = "time_coverage_end (UTC)"
MIN_TIME = "minTime (UTC)"
MAX_TIME = "maxTime (UTC)"

VOTO_INSTITUTION = "VOTO"

#: ERDDAP table with one row per VOTO OG1 file.
METADATA_TABLE = "meta_og1"
REALTIME_SUFFIX = "_R"
DELAYED_SUFFIX = "_D"


# --------------------------------------------------------------------------- #
# Loading tables from ERDDAP
# --------------------------------------------------------------------------- #


def load_erddap_table(
    server: str, dataset_id: str, backup_file: Path, index_col: str = "datasetID"
) -> pd.DataFrame:
    """Download a tabledap dataset as a DataFrame indexed by ``index_col``.

    A pickled copy is written to ``backup_file`` on success and read back when
    the server cannot be reached, so the dashboard keeps working offline.
    """
    from erddapy import ERDDAP  # erddapy contacts the network when imported

    e = ERDDAP(server=server, protocol="tabledap", response="csv")
    e.dataset_id = dataset_id
    try:
        df = e.to_pandas(index_col=index_col, date_format="%f")
    except Exception as err:
        if not backup_file.is_file():
            raise RuntimeError(
                f"Could not download '{dataset_id}' from {server} and no "
                f"cached copy exists at {backup_file}"
            ) from err
        logger.warning("Could not update %s from ERDDAP (%s), using cache", dataset_id, err)
        with open(backup_file, "rb") as f:
            return pickle.load(f)
    backup_file.parent.mkdir(parents=True, exist_ok=True)
    with open(backup_file, "wb") as f:
        pickle.dump(df, f)
    return df


def _parse_time_columns(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Parse UTC timestamp columns into timezone-naive datetimes (still UTC)."""
    for column in columns:
        df[column] = pd.to_datetime(df[column], utc=True).dt.tz_convert(None)
    return df


def load_voto_datasets(config: Config) -> pd.DataFrame:
    """Load the VOTO ``allDatasets`` table (one row per ERDDAP dataset)."""
    df = load_erddap_table(
        config.voto.server, "allDatasets", config.data_dir / "allDatasetsVOTO.pkl"
    )
    return _parse_time_columns(df, [MIN_TIME, MAX_TIME])


def load_voto_metadata(config: Config) -> pd.DataFrame:
    """Load the VOTO mission metadata table (one row per mission, see :func:`mission_rows`)."""
    df = load_erddap_table(
        config.voto.server, METADATA_TABLE, config.data_dir / "metadata_og1.pkl", index_col="id"
    )
    return prepare_metadata(mission_rows(df))


def load_gdac_datasets(config: Config) -> pd.DataFrame:
    """Load and filter the IOOS GDAC ``allDatasets`` table."""
    df = load_erddap_table(
        config.gdac.server, "allDatasets", config.data_dir / "allDatasetsGDAC.pkl"
    )
    df = df.drop(index="allDatasets", errors="ignore")
    df = _parse_time_columns(df, [MIN_TIME, MAX_TIME])
    return filter_gdac_datasets(df, config.gdac)


def filter_gdac_datasets(df: pd.DataFrame, gdac: GdacConfig) -> pd.DataFrame:
    """Restrict the GDAC table to glider datasets of the configured period."""
    if "cdm_data_type" in df:
        df = df[df["cdm_data_type"] == "TrajectoryProfile"]
    if gdac.year is not None:
        df = df[df[MIN_TIME].dt.year == gdac.year]
    if gdac.month is not None:
        df = df[df[MIN_TIME].dt.month == gdac.month]
    df = df.iloc[: gdac.max_datasets]
    # Some institutions' files currently fail to download from the GDAC.
    return df[~df["institution"].isin(gdac.exclude_institutions)]


# --------------------------------------------------------------------------- #
# Metadata cleaning
# --------------------------------------------------------------------------- #


def simplify_basin(basin) -> str:
    """Map the free-text ``basin`` attribute onto a SAMBA observatory name."""
    if not isinstance(basin, str):
        return "undefined"  # empty basin arrives as NaN
    first = basin.split(",")[0]
    if first == "Bornholm Basin":
        return "Bornholm Basin"
    if first == "Eastern Gotland Basin" or basin in (
        "Northern Baltic Proper, Eastern Gotland Basin",
        "Northern Baltic Proper",
    ):
        return "Eastern Gotland"
    if first in ("Skagerrak", "Kattegat"):
        return "Skagerrak, Kattegat"
    if first == "Western Gotland Basin":
        return "Western Gotland"
    if first in ("Åland Sea", "\\u00c5land Sea", "\\u00c3\\u0085land Sea"):
        return "Åland Sea"
    return basin


def mission_rows(files: pd.DataFrame) -> pd.DataFrame:
    """Reduce the OG1 file table to one row per mission.

    Keeps the real-time file of every mission, and the delayed-mode file of
    missions that have no real-time file.
    """
    stems = files.index.map(dataset_stem)
    realtime = files.index.str.endswith(REALTIME_SUFFIX)
    has_realtime = stems.isin(stems[realtime])
    return files[realtime | ~has_realtime]


def prepare_metadata(metadata: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw VOTO metadata table for display and filtering."""
    metadata = metadata.copy()
    metadata["basin"] = metadata["basin"].apply(simplify_basin)
    return _parse_time_columns(metadata, [TIME_START, TIME_END])


# --------------------------------------------------------------------------- #
# Mission selection
# --------------------------------------------------------------------------- #


def dataset_stem(dataset_id: str) -> str:
    """Dataset ID without the data mode suffix.

    ``sea044_20250610T1408_R``, ``sea044_20250610T1408_D`` and
    ``sea044_20250610T1408`` all map to ``sea044_20250610T1408``.
    """
    return dataset_id.removesuffix(REALTIME_SUFFIX).removesuffix(DELAYED_SUFFIX)


def preferred_dataset_id(mission_id: str, available_ids) -> str:
    """Return the delayed-mode ID for a mission if it exists, else the mission ID."""
    delayed_id = dataset_stem(mission_id) + DELAYED_SUFFIX
    return delayed_id if delayed_id in available_ids else mission_id


def adcp_mission_name(metadata_row: pd.Series) -> str:
    """Name of a mission's ADCP file, ``<name>_adcp_proc.nc``.

    The ADCP files still follow the naming of the pre-OG1 datasets (e.g.
    ``SEA044_M106``), which the metadata table keeps in its ``dataset_id``
    column (``nrt_SEA044_M106`` / ``delayed_SEA044_M106``).
    """
    return metadata_row["dataset_id"].removeprefix("delayed_").removeprefix("nrt_")


def select_missions(metadata: pd.DataFrame, selection: SelectionConfig) -> pd.DataFrame:
    """Filter the metadata table down to the missions in ``selection``.

    Returns the selected rows sorted by mission start time.
    """
    if selection.dataset_ids:
        wanted = {dataset_stem(dsid) for dsid in selection.dataset_ids}
        stems = metadata.index.map(dataset_stem)
        missing = sorted(wanted - set(stems))
        if missing:
            logger.warning("Requested missions not found in metadata: %s", missing)
        selected = metadata.loc[stems.isin(wanted)]
    else:
        mask = pd.Series(True, index=metadata.index)
        if selection.project:
            mask &= metadata["project"] == selection.project
        if selection.basins:
            mask &= metadata["basin"].isin(selection.basins)
        if selection.years:
            mask &= metadata[TIME_START].dt.year.isin(selection.years)
        selected = metadata[mask]

    excluded = {dataset_stem(dsid) for dsid in selection.exclude_dataset_ids}
    selected = selected[~selected.index.map(dataset_stem).isin(excluded)]
    selected = selected.sort_values(TIME_START)
    if selection.latest:
        selected = selected.iloc[-selection.latest :]
    return selected


def drop_overlaps_fast(metadata: pd.DataFrame) -> pd.DataFrame:
    """Keep one mission per start date, preferring the longest one.

    Used to avoid drawing several gliders on top of each other when a whole
    observatory is shown.
    """
    duration = metadata[TIME_END] - metadata[TIME_START]
    startdate = metadata[TIME_START].dt.date
    order = pd.DataFrame({"startdate": startdate, "duration": duration}).sort_values(
        ["startdate", "duration"], ascending=[True, False]
    )
    remaining = order[["startdate"]].drop_duplicates().index
    return metadata.loc[remaining]
