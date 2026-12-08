import pandas as pd
import pytest

from glider_dashboard import datasets
from glider_dashboard.config import SelectionConfig


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Bornholm Basin, Eastern Gotland Basin", "Bornholm Basin"),
        ("Northern Baltic Proper", "Eastern Gotland"),
        ("Eastern Gotland Basin, Northern Baltic Proper", "Eastern Gotland"),
        ("Kattegat, Skagerrak", "Skagerrak, Kattegat"),
        ("\\u00c5land Sea", "Åland Sea"),
        ("Arkona Basin", "Arkona Basin"),
        (float("nan"), "undefined"),
    ],
)
def test_simplify_basin(raw, expected):
    assert datasets.simplify_basin(raw) == expected


def test_stem_and_preferred_ids():
    assert datasets.dataset_stem("sea067_20211024T0551") == "sea067_20211024T0551"
    assert datasets.dataset_stem("sea067_20211024T0551_D") == "sea067_20211024T0551"
    available = ["a_R", "a_D", "b_R", "c_D"]
    assert datasets.preferred_dataset_id("a_R", available) == "a_D"
    assert datasets.preferred_dataset_id("b_R", available) == "b_R"
    assert datasets.preferred_dataset_id("c_D", available) == "c_D"


def test_mission_rows_prefer_realtime_files():
    files = pd.DataFrame(index=["a_D", "a_R", "b_R", "c_D"])
    assert list(datasets.mission_rows(files).index) == ["a_R", "b_R", "c_D"]


def test_adcp_mission_name_uses_pre_og1_dataset_id():
    assert datasets.adcp_mission_name(pd.Series({"dataset_id": "delayed_SEA044_M106"})) == "SEA044_M106"
    assert datasets.adcp_mission_name(pd.Series({"dataset_id": "nrt_SEA044_M106"})) == "SEA044_M106"


def test_select_missions_filters(metadata):
    selection = SelectionConfig(basins=["Bornholm Basin"], latest=None, exclude_dataset_ids=[])
    assert list(datasets.select_missions(metadata, selection).index) == [
        "sea001_20240101T0000_R",
        "sea002_20240301T0000_R",
    ]

    selection.latest = 1
    assert list(datasets.select_missions(metadata, selection).index) == ["sea002_20240301T0000_R"]

    selection = SelectionConfig(basins=[], years=[2023], latest=None)
    assert datasets.select_missions(metadata, selection).empty


def test_select_missions_explicit_ids_override_filters(metadata):
    selection = SelectionConfig(
        dataset_ids=["sea003_20240501T0000", "sea001_20240101T0000_D", "sea999_20240101T0000_R"],
        basins=["Bornholm Basin"],
        exclude_dataset_ids=["sea001_20240101T0000_R"],
    )
    assert list(datasets.select_missions(metadata, selection).index) == ["sea003_20240501T0000_R"]


def test_drop_overlaps_keeps_longest_mission_per_start_date():
    meta = pd.DataFrame(
        {
            datasets.TIME_START: pd.to_datetime(["2024-01-01 08:00", "2024-01-01 12:00", "2024-02-01 00:00"]),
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
