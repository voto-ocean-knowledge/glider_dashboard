import numpy as np
import polars as pl
import pytest

from glider_dashboard.processing import add_dive_column, concat_missions, mixed_layer_depth


def test_concat_missions_keeps_profile_numbers_unique(make_mission):
    a = make_mission("2024-01-01", n_profiles=4).lazy()
    b = make_mission("2024-02-01", n_profiles=3).drop("PSAL").lazy()
    combined = concat_missions([a, b]).collect()
    assert combined["PROFILE_NUMBER"].max() == 7
    assert combined["PROFILE_NUMBER"].n_unique() == 7
    assert combined["PSAL"].null_count() == b.collect().height


def test_add_dive_column():
    df = pl.DataFrame({"PROFILE_NUMBER": [1.0, 2.0], "PROFILE_DIRECTION": [1.0, -1.0]})
    assert add_dive_column(df)["dives"].to_list() == [1.0, 2.5]


@pytest.mark.parametrize("profile", [1, 2], ids=["descending", "ascending"])
def test_mixed_layer_depth_of_single_profile(make_mission, profile):
    df = make_mission("2024-01-01", mixed_layer=20.0).filter(pl.col("PROFILE_NUMBER") == profile)
    result = mixed_layer_depth(df, "TEMP", thresh=0.3, ref_depth=5)
    assert result["mld"].item() == pytest.approx(20.0)
    assert result["time"].item() == df["time"].min()


def test_mixed_layer_depth_of_all_profiles(make_mission):
    df = make_mission("2024-01-01", n_profiles=6, mixed_layer=20.0)
    result = mixed_layer_depth(df.lazy(), "TEMP", thresh=0.3, ref_depth=5)
    assert result.height == 6
    assert result["mld"].to_list() == pytest.approx([20.0] * 6)


def test_mixed_layer_depth_ignores_values_above_reference_depth(make_mission):
    # a warm surface layer above the reference depth is not the base of the mixed layer
    df = make_mission("2024-01-01", mixed_layer=20.0).filter(pl.col("PROFILE_NUMBER") == 1)
    df = df.with_columns(
        pl.when(pl.col("depth") < 3).then(pl.col("TEMP") + 2).otherwise(pl.col("TEMP")).alias("TEMP")
    )
    result = mixed_layer_depth(df, "TEMP", thresh=0.3, ref_depth=5)
    assert result["mld"].item() == pytest.approx(20.0)


def test_mixed_layer_depth_without_reference_depth_data(make_mission):
    df = make_mission("2024-01-01").filter(
        (pl.col("PROFILE_NUMBER") == 1) & (pl.col("depth") > 30)
    )
    result = mixed_layer_depth(df, "TEMP", thresh=0.3, ref_depth=5)
    assert np.isnan(result["mld"].item())
