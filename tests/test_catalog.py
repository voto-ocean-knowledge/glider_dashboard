"""DataCatalog construction, GDAC harmonisation and caching (no network)."""

import pandas as pd
import polars as pl
import pytest

from glider_dashboard import catalog as catalog_module
from glider_dashboard import datasets
from glider_dashboard.catalog import DataCatalog, get_catalog
from glider_dashboard.config import Config, SelectionConfig


def test_catalog_without_data(tmp_path, metadata, voto_datasets, caplog):
    catalog = DataCatalog(tmp_path, metadata, metadata, voto_datasets)
    assert catalog.mission_ids == []
    assert catalog.metadata.empty
    assert catalog.variables == []
    assert "No mission data found" in caplog.text


@pytest.fixture
def gdac_datasets():
    return pd.DataFrame(
        {
            datasets.MIN_TIME: [pd.Timestamp("2024-06-01")],
            datasets.MAX_TIME: [pd.Timestamp("2024-06-10")],
            "institution": ["Some Uni"],
        },
        index=pd.Index(["gdac_glider_1"], name="datasetID"),
    )


def write_gdac_mission(data_dir, dsid):
    """A GDAC-style file: profile_id, string columns, tz-aware microsecond time."""
    frame = pl.DataFrame(
        {
            "time": pd.date_range("2024-06-01", periods=4, freq="h", tz="UTC"),
            "depth": [1.0, 2.0, 3.0, 4.0],
            "temperature": [10.0, 9.0, 8.0, 7.0],
            "profile_id": [1.0, 1.0, 2.0, 2.0],
            # VOTO datasets on the GDAC carry profile_num as well
            "profile_num": [5.0, 5.0, 6.0, 6.0],
            "trajectory": ["glider_1"] * 4,
        }
    ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    frame.write_parquet(data_dir / f"{dsid}.parquet")
    frame.write_parquet(data_dir / f"{dsid}_small.parquet")


def test_catalog_with_gdac_data(data_dir, metadata, voto_datasets, gdac_datasets):
    write_gdac_mission(data_dir, "gdac_glider_1")
    catalog = DataCatalog(data_dir, metadata, metadata, voto_datasets, gdac_datasets)

    assert catalog.has_gdac
    assert catalog.mission_ids[-1] == "gdac_glider_1"
    assert "gdac_glider_1" in catalog.all_datasets.index
    assert "gdac_glider_1" not in catalog.metadata.index
    assert catalog.missions.loc["gdac_glider_1", datasets.MAX_TIME] == pd.Timestamp("2024-06-10")

    frame = catalog.frame("gdac_glider_1").collect()
    assert "trajectory" not in frame.columns
    assert "profile_id" not in frame.columns
    assert frame["profile_num"].to_list() == [1.0, 1.0, 2.0, 2.0]
    assert frame.schema["time"] == pl.Datetime("ns")


def test_catalog_skips_missing_gdac_data(data_dir, metadata, voto_datasets, gdac_datasets):
    catalog = DataCatalog(data_dir, metadata, metadata, voto_datasets, gdac_datasets)
    assert catalog.has_gdac
    assert "gdac_glider_1" not in catalog.mission_ids


def test_catalog_from_config(data_dir, metadata, voto_datasets, monkeypatch):
    monkeypatch.setattr(datasets, "load_voto_metadata", lambda config: metadata)
    monkeypatch.setattr(datasets, "load_voto_datasets", lambda config: voto_datasets)

    def no_gdac(config):
        raise AssertionError("GDAC is disabled")

    monkeypatch.setattr(datasets, "load_gdac_datasets", no_gdac)
    config = Config(data_dir=data_dir, selection=SelectionConfig(basins=["Bornholm Basin"]))
    catalog = DataCatalog.from_config(config)

    assert not catalog.has_gdac
    assert catalog.mission_ids == ["nrt_SEA001_M1", "nrt_SEA002_M2"]
    assert len(catalog.all_metadata) == len(metadata)


@pytest.fixture
def fresh_cache():
    get_catalog.cache_clear()
    yield
    get_catalog.cache_clear()


def test_get_catalog_is_cached_per_config_path(monkeypatch, fresh_cache):
    calls = []
    monkeypatch.setattr(catalog_module, "load_config", lambda path: f"config:{path}")

    def from_config(config):
        calls.append(config)
        return object()

    monkeypatch.setattr(DataCatalog, "from_config", from_config)

    first = get_catalog("a.yaml")
    assert get_catalog("a.yaml") is first
    assert get_catalog("b.yaml") is not first
    assert calls == ["config:a.yaml", "config:b.yaml"]
