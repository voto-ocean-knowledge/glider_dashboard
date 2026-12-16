import pandas as pd
import pytest

from glider_dashboard import datasets
from glider_dashboard.config import Config, GdacConfig, SelectionConfig


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Bornholm Basin, Eastern Gotland Basin", "Bornholm Basin"),
        ("Northern Baltic Proper", "Eastern Gotland"),
        ("Eastern Gotland Basin, Northern Baltic Proper", "Eastern Gotland"),
        ("Kattegat, Skagerrak", "Skagerrak, Kattegat"),
        ("Western Gotland Basin, Northern Baltic Proper", "Western Gotland"),
        ("\\u00c5land Sea", "Åland Sea"),
        ("Arkona Basin", "Arkona Basin"),
        (float("nan"), "undefined"),
    ],
)
def test_simplify_basin(raw, expected):
    assert datasets.simplify_basin(raw) == expected


def test_mission_and_preferred_ids():
    assert datasets.mission_id("SEA067_M15") == "nrt_SEA067_M15"
    assert datasets.mission_id("delayed_SEA067_M15") == "nrt_SEA067_M15"
    available = ["nrt_A_M1", "delayed_A_M1", "nrt_B_M2"]
    assert datasets.preferred_dataset_id("nrt_A_M1", available) == "delayed_A_M1"
    assert datasets.preferred_dataset_id("nrt_B_M2", available) == "nrt_B_M2"


def test_select_missions_filters(metadata):
    selection = SelectionConfig(basins=["Bornholm Basin"], latest=None, exclude_dataset_ids=[])
    assert list(datasets.select_missions(metadata, selection).index) == [
        "nrt_SEA001_M1",
        "nrt_SEA002_M2",
    ]

    selection.latest = 1
    assert list(datasets.select_missions(metadata, selection).index) == ["nrt_SEA002_M2"]

    selection = SelectionConfig(basins=[], years=[2023], latest=None)
    assert datasets.select_missions(metadata, selection).empty


def test_select_missions_explicit_ids_override_filters(metadata):
    selection = SelectionConfig(
        dataset_ids=["SEA003_M3", "delayed_SEA001_M1", "nrt_SEA999_M9"],
        basins=["Bornholm Basin"],
        exclude_dataset_ids=["nrt_SEA001_M1"],
    )
    assert list(datasets.select_missions(metadata, selection).index) == ["nrt_SEA003_M3"]


def test_drop_overlaps_keeps_longest_mission_per_start_date():
    meta = pd.DataFrame(
        {
            datasets.TIME_START: pd.to_datetime(
                ["2024-01-01 08:00", "2024-01-01 12:00", "2024-02-01 00:00"]
            ),
            datasets.TIME_END: pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-10"]),
        },
        index=["short", "long", "other"],
    )
    assert sorted(datasets.drop_overlaps_fast(meta).index) == ["long", "other"]


def test_erddap_table_falls_back_to_cache(tmp_path, monkeypatch):
    import erddapy

    table = pd.DataFrame({"x": [1]}, index=pd.Index(["ds"], name="datasetID"))
    monkeypatch.setattr(erddapy.ERDDAP, "to_pandas", lambda self, **kw: table)
    backup = tmp_path / "table.pkl"
    datasets.load_erddap_table("https://example.org/erddap", "allDatasets", backup)
    assert backup.is_file()

    def offline(self, **kw):
        raise OSError("no network")

    monkeypatch.setattr(erddapy.ERDDAP, "to_pandas", offline)
    cached = datasets.load_erddap_table("https://example.org/erddap", "allDatasets", backup)
    pd.testing.assert_frame_equal(cached, table)

    with pytest.raises(RuntimeError, match="no cached copy"):
        datasets.load_erddap_table("https://example.org/erddap", "x", tmp_path / "missing.pkl")


@pytest.fixture
def fake_erddap(monkeypatch):
    """Serve ``load_erddap_table`` from a dict of tables and record the backup paths."""
    tables = {}
    backups = {}

    def load(server, dataset_id, backup_file):
        backups[dataset_id] = backup_file
        return tables[dataset_id].copy()

    monkeypatch.setattr(datasets, "load_erddap_table", load)
    return tables, backups


def test_load_voto_datasets_parses_times(tmp_path, fake_erddap):
    tables, backups = fake_erddap
    tables["allDatasets"] = pd.DataFrame(
        {
            datasets.MIN_TIME: ["2024-01-01T00:00:00Z"],
            datasets.MAX_TIME: ["2024-01-20T12:00:00Z"],
        },
        index=["nrt_SEA001_M1"],
    )
    df = datasets.load_voto_datasets(Config(data_dir=tmp_path))

    assert backups["allDatasets"] == tmp_path / "allDatasetsVOTO.pkl"
    assert df.loc["nrt_SEA001_M1", datasets.MAX_TIME] == pd.Timestamp("2024-01-20 12:00")
    assert df[datasets.MIN_TIME].dt.tz is None


def test_load_voto_metadata_cleans_table(tmp_path, fake_erddap):
    tables, backups = fake_erddap
    tables["meta_metadata_table"] = pd.DataFrame(
        {
            "basin": ["Kattegat, Skagerrak", None],
            "glider_serial": [[1, 2], "123"],
            datasets.TIME_START: ["2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z"],
            datasets.TIME_END: ["2024-01-20T00:00:00Z", "2024-02-20T00:00:00Z"],
        },
        index=["nrt_SEA001_M1", "nrt_SEA002_M2"],
    )
    df = datasets.load_voto_metadata(Config(data_dir=tmp_path))

    assert backups["meta_metadata_table"] == tmp_path / "metadata.pkl"
    assert df["basin"].tolist() == ["Skagerrak, Kattegat", "undefined"]
    assert df["glider_serial"].tolist() == ["[1, 2]", "'123'"]
    assert df.loc["nrt_SEA002_M2", datasets.TIME_START] == pd.Timestamp("2024-02-01")
    assert df[datasets.TIME_END].dt.tz is None


def test_load_gdac_datasets_drops_header_row_and_filters(tmp_path, fake_erddap):
    tables, backups = fake_erddap
    tables["allDatasets"] = pd.DataFrame(
        {
            datasets.MIN_TIME: ["", "2024-01-05T00:00:00Z", "2023-01-05T00:00:00Z"],
            datasets.MAX_TIME: ["", "2024-02-05T00:00:00Z", "2023-02-05T00:00:00Z"],
            "cdm_data_type": ["Other", "TrajectoryProfile", "TrajectoryProfile"],
            "institution": ["", "Some Uni", "Some Uni"],
        },
        index=["allDatasets", "glider_2024", "glider_2023"],
    )
    config = Config(data_dir=tmp_path, gdac=GdacConfig(year=2024, month=1))
    df = datasets.load_gdac_datasets(config)

    assert backups["allDatasets"] == tmp_path / "allDatasetsGDAC.pkl"
    assert list(df.index) == ["glider_2024"]


@pytest.fixture
def gdac_table():
    return pd.DataFrame(
        {
            datasets.MIN_TIME: pd.to_datetime(
                ["2026-04-01", "2026-04-02", "2025-04-03", "2026-05-01", "2026-04-05", "2026-04-06"]
            ),
            "cdm_data_type": ["TrajectoryProfile", "TimeSeries", *["TrajectoryProfile"] * 4],
            "institution": ["Good", "Good", "Good", "Good", "Bad", "Good"],
        },
        index=["keep_1", "wrong_type", "wrong_year", "wrong_month", "bad_institution", "keep_2"],
    )


def test_filter_gdac_datasets(gdac_table):
    gdac = GdacConfig(year=2026, month=4, max_datasets=10, exclude_institutions=["Bad"])
    assert list(datasets.filter_gdac_datasets(gdac_table, gdac).index) == ["keep_1", "keep_2"]

    # max_datasets is applied before excluding institutions
    gdac.max_datasets = 1
    assert list(datasets.filter_gdac_datasets(gdac_table, gdac).index) == ["keep_1"]


def test_filter_gdac_datasets_without_optional_filters(gdac_table):
    gdac = GdacConfig(year=None, month=None, max_datasets=10, exclude_institutions=["Bad"])
    df = gdac_table.drop(columns="cdm_data_type")
    assert list(datasets.filter_gdac_datasets(df, gdac).index) == [
        "keep_1",
        "wrong_type",
        "wrong_year",
        "wrong_month",
        "keep_2",
    ]
