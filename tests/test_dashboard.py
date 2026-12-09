"""Smoke tests of the catalog and dashboard on synthetic data (no network)."""

import datashader as dsh
import holoviews as hv
from holoviews.operation.datashader import rasterize
import numpy as np
import panel as pn
import polars as pl

from glider_dashboard.dashboard import GliderDashboard, cbar_range_name, create_metadata_table

hv.extension("bokeh")


def test_catalog_uses_delayed_data_when_available(catalog):
    assert catalog.mission_ids == ["sea001_20240101T0000_R", "sea002_20240301T0000_R", "sea003_20240501T0000_R"]
    assert catalog.data_id("sea001_20240101T0000_R") == "sea001_20240101T0000_D"
    assert catalog.data_id("sea002_20240301T0000_R") == "sea002_20240301T0000_R"
    assert {"TEMP", "PSAL", "time", "depth"} <= set(catalog.variables)
    assert isinstance(catalog.frame("sea001_20240101T0000_R", small=True), pl.LazyFrame)


def test_catalog_skips_missions_without_files(catalog, data_dir, metadata, voto_datasets):
    (data_dir / "sea002_20240301T0000_R_small.parquet").unlink()
    reduced = type(catalog)(data_dir, metadata, metadata, voto_datasets)
    assert "sea002_20240301T0000_R" not in reduced.mission_ids
    assert "sea002_20240301T0000_R" not in reduced.metadata.index


def test_dashboard_choices_come_from_catalog(catalog):
    dashboard = GliderDashboard(catalog)
    assert dashboard.param.pick_variables.objects == catalog.variables
    assert dashboard.param.pick_dsids.objects == {
        "sea001_20240101T0000": "sea001_20240101T0000_R",
        "sea002_20240301T0000": "sea002_20240301T0000_R",
        "sea003_20240501T0000": "sea003_20240501T0000_R",
    }
    for variable in catalog.variables:
        assert cbar_range_name(variable) in dashboard.param


def test_colorbar_slider_triggers_redraw(catalog):
    dashboard = GliderDashboard(catalog)
    events = []
    dashboard.param.watch(lambda e: events.append(e.name), "refresh_plots")
    setattr(dashboard, cbar_range_name("TEMP"), (2, 8))
    assert events == ["refresh_plots"]


def test_viewport_selects_observatory_missions(catalog):
    dashboard = GliderDashboard(catalog, pick_basin="Bornholm Basin")
    x_range = (np.datetime64("2024-01-10"), np.datetime64("2024-02-01"))
    assert list(dashboard.load_viewport_datasets(x_range).index) == ["sea001_20240101T0000_R"]
    assert len(dashboard.load_viewport_datasets((None, None))) == 2

    dashboard.pick_toggle = "DatasetID"
    dashboard.pick_dsids = ["sea003_20240501T0000_R"]
    assert list(dashboard.load_viewport_datasets((None, None)).index) == ["sea003_20240501T0000_R"]


def test_section_data_and_statistics(catalog):
    dashboard = GliderDashboard(catalog, pick_variables=["TEMP", "PSAL"])
    points = dashboard.get_xsection_raster(x_range=(None, None), y_range=(None, None), x=None, y=None)
    assert isinstance(points, hv.Points)
    data = dashboard.data_in_view.collect()
    # two Bornholm missions with 6 profiles each, renumbered consecutively
    assert data["PROFILE_NUMBER"].max() == 12
    assert dashboard._stat("max", "TEMP") == 15.0

    xlim, ylim, _ = dashboard._scatter_limits()
    assert xlim[0] < xlim[1] and ylim[0] < ylim[1]

    mld = dashboard.mixed_layer_depth("TEMP", thresh=0.3, ref_depth=5)
    assert mld.height == 12


def test_layouts_build(catalog):
    dashboard = GliderDashboard(catalog)
    assert isinstance(dashboard.create_dynmap(), pn.Column)
    dashboard.pick_scatter_bool = True
    dashboard.pick_mld = True
    dashboard.pick_contours = "same as above"
    assert isinstance(dashboard.create_dynmap(), pn.Column)
    assert isinstance(dashboard.create_app_instance(), pn.Row)
    assert isinstance(create_metadata_table(catalog), pn.Row)


def test_viewport_uses_time_coverage_of_shown_data(catalog):
    """SEA001's real-time data ends on Jan 20, its delayed data (which is shown) on Jan 25."""
    dashboard = GliderDashboard(catalog, pick_basin="Bornholm Basin")
    x_range = (np.datetime64("2024-01-21"), np.datetime64("2024-01-23"))
    assert list(dashboard.load_viewport_datasets(x_range).index) == ["sea001_20240101T0000_R"]


def test_view_without_missions_draws_empty_plot(catalog):
    dashboard = GliderDashboard(catalog, pick_basin="Bornholm Basin")
    x_range = (np.datetime64("2024-02-01"), np.datetime64("2024-02-02"))  # between missions
    points = dashboard.get_xsection_raster(x_range=x_range, y_range=(0, 50), x=np.nan, y=np.nan)
    assert len(points) == 0
    hv.render(rasterize(points, aggregator=dsh.mean("TEMP")))  # must not raise


def test_new_scatter_variable_gets_statistics(catalog):
    dashboard = GliderDashboard(catalog, pick_variables=["TEMP"])
    dashboard.get_xsection_raster(x_range=(None, None), y_range=(None, None), x=None, y=None)
    dashboard.pick_scatter_bool = True
    dashboard.pick_scatter = "custom"
    dashboard.pick_scatter_x = "PROFILE_DIRECTION"  # not in the statistics yet
    xlim, _, _ = dashboard._scatter_limits()
    assert xlim[0] < xlim[1]
    assert isinstance(dashboard.create_dynmap(), pn.Column)
