"""Tests for the hierarchy filter."""

from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from parametrization import Parametrization as P
from shapely import box

from overturemaestro.advanced_functions import (
    convert_geometry_to_wide_form_parquet,
    convert_geometry_to_wide_form_parquet_for_all_types,
    convert_geometry_to_wide_form_parquet_for_multiple_types,
)
from overturemaestro.functions import (
    convert_geometry_to_geodataframe,
    convert_geometry_to_parquet_for_multiple_types,
)
from overturemaestro.hierarchy_filter import (
    _get_category_paths,
    hierarchy_filter_to_pyarrow_expression,
    resolve_hierarchy_filter,
)
from tests.conftest import TEST_RELEASE_VERSION

# Monaco, bigger than the default test bounding box to have features in every tested category
GEOMETRY = box(7.416, 43.725, 7.4295, 43.7385)
BIG_ROADS = {"transportation": {"segment": {"road": ["primary", "secondary"]}}}


def _descendant_categories(category: str) -> set[str]:
    return {
        name
        for name, path in _get_category_paths("places", "place", TEST_RELEASE_VERSION).items()
        if category in path
    }


@P.parameters("hierarchy_filter", "expected")  # type: ignore
@P.case(
    "Whole theme",
    {"buildings": True},
    {("buildings", "building"): None, ("buildings", "building_part"): None},
)  # type: ignore
@P.case("Type as string", {"base": "water"}, {("base", "water"): None})  # type: ignore
@P.case("Type in list", {"base": ["water"]}, {("base", "water"): None})  # type: ignore
@P.case("Type in dict", {"base": {"water": True}}, {("base", "water"): None})  # type: ignore
@P.case(
    "Nested names",
    BIG_ROADS,
    {("transportation", "segment"): [("road", "primary"), ("road", "secondary")]},
)  # type: ignore
@P.case(
    "List with strings and dicts",
    {"base": ["water", {"infrastructure": ["bridge"]}]},
    {("base", "water"): None, ("base", "infrastructure"): [("bridge",)]},
)  # type: ignore
@P.case(
    "Whole type overrides names",
    {"base": ["water", {"water": ["lake"]}]},
    {("base", "water"): None},
)  # type: ignore
@P.case(
    "Places categories from any level are collapsed",
    {"places": {"place": ["food_and_drink", "restaurant", "pizza_restaurant"]}},
    {("places", "place"): [("food_and_drink",)]},
)  # type: ignore
@P.case(
    "Groups are merged",
    {
        "food": {"places": {"place": ["food_and_drink"]}},
        "restaurants": {"places": {"place": ["restaurant"]}},
        "roads": BIG_ROADS,
    },
    {
        ("places", "place"): [("food_and_drink",)],
        ("transportation", "segment"): [("road", "primary"), ("road", "secondary")],
    },
)  # type: ignore
def test_resolve_hierarchy_filter(hierarchy_filter: Any, expected: Any) -> None:
    """Test if the filter is resolved into paths per theme type pair."""
    assert resolve_hierarchy_filter(hierarchy_filter, release=TEST_RELEASE_VERSION) == expected


@P.parameters("hierarchy_filter", "message")  # type: ignore
@P.case("Empty", {}, "doesn't select anything")  # type: ignore
@P.case("False value", {"base": False}, "Unsupported hierarchy filter value")  # type: ignore
@P.case("Number in list", {"base": ["water", 1]}, "Unsupported hierarchy filter value")  # type: ignore
@P.case("Wrong type", {"base": {"wrong_type": True}}, "isn't an available type")  # type: ignore
@P.case(
    "Themes mixed with groups",
    {"base": True, "group": {"buildings": True}},
    "either all themes or all group names",
)  # type: ignore
@P.case("Group without dict", {"group": True}, "must be a dictionary")  # type: ignore
@P.case("Skipped level", {"transportation": {"segment": ["primary"]}}, "isn't under")  # type: ignore
@P.case("Wrong parent", {"base": {"water": ["primary"]}}, "isn't under")  # type: ignore
@P.case(
    "Type without hierarchy",
    {"divisions": {"division": ["country"]}},
    "doesn't have a hierarchy",
)  # type: ignore
@P.case(
    "Nested places categories",
    {"places": {"place": {"food_and_drink": ["restaurant"]}}},
    "flat list",
)  # type: ignore
@P.case("Unknown places category", {"places": {"place": ["eat_and_drink"]}}, "isn't a category")  # type: ignore
def test_wrong_hierarchy_filter(hierarchy_filter: Any, message: str) -> None:
    """Test if a wrong filter raises a readable error."""
    with pytest.raises(ValueError, match=message):
        resolve_hierarchy_filter(hierarchy_filter, release=TEST_RELEASE_VERSION)


@P.parameters("include_alternate_categories", "expected_ids")  # type: ignore
@P.case("Primary only", False, ["primary"])  # type: ignore
@P.case("With alternates", True, ["primary", "last_alternate"])  # type: ignore
def test_places_expression(include_alternate_categories: bool, expected_ids: list[str]) -> None:
    """Test if places are matched by any element of a long alternates list, but not partially."""
    other_categories = sorted(set(_get_category_paths("places", "place", TEST_RELEASE_VERSION)))
    other_categories = [
        c for c in other_categories if c not in _descendant_categories("restaurant")
    ]
    table = pa.table(
        {
            "id": ["primary", "last_alternate", "partial_name", "no_alternates"],
            "taxonomy": [
                {"primary": "restaurant", "alternates": None},
                {
                    "primary": other_categories[0],
                    "alternates": [*other_categories[1:40], "restaurant"],
                },
                {"primary": other_categories[0], "alternates": ["restaurant_x", "x_restaurant"]},
                {"primary": other_categories[0], "alternates": None},
            ],
        }
    )
    expression = hierarchy_filter_to_pyarrow_expression(
        "places",
        "place",
        [("food_and_drink", "restaurant")],
        TEST_RELEASE_VERSION,
        include_alternate_categories=include_alternate_categories,
    )

    assert ds.dataset(table).to_table(filter=expression)["id"].to_pylist() == expected_ids


def test_raw_filter_matches_manual_filtering(test_release_version: str) -> None:
    """Test if the filtered data is the same as the data filtered manually."""
    all_segments = convert_geometry_to_geodataframe(
        "transportation", "segment", GEOMETRY, release=test_release_version
    )
    big_roads = convert_geometry_to_geodataframe(
        "transportation",
        "segment",
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter={"road": ["primary", "secondary"]},
    )
    expected_ids = all_segments[
        (all_segments["subtype"] == "road") & all_segments["class"].isin(["primary", "secondary"])
    ].index

    assert len(big_roads) > 0
    assert set(big_roads.index) == set(expected_ids)


def test_raw_places_filter_selects_descendants(test_release_version: str) -> None:
    """Test if a places category selects all its descendants by the primary category."""
    places = convert_geometry_to_geodataframe(
        "places",
        "place",
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter=["food_and_drink"],
    )
    primary_categories = set(places["taxonomy"].apply(lambda taxonomy: taxonomy["primary"]))

    assert len(primary_categories) > 1
    assert primary_categories.issubset(_descendant_categories("food_and_drink"))


def test_raw_theme_type_pairs_from_filter(test_release_version: str) -> None:
    """Test if theme type pairs are taken from the filter."""
    result_paths = convert_geometry_to_parquet_for_multiple_types(
        None,
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter={**BIG_ROADS, "base": {"water": True}},
    )

    assert [path.parts[-3:-1] for path in result_paths] == [
        ("theme=transportation", "type=segment"),
        ("theme=base", "type=water"),
    ]


@P.parameters("theme_type_pairs", "pyarrow_filters", "hierarchy_filter", "message")  # type: ignore
@P.case("Nothing", None, None, None, "Theme type pairs are required")  # type: ignore
@P.case("Pyarrow filters without pairs", None, [None], BIG_ROADS, "require theme type pairs")  # type: ignore
@P.case(
    "Filter outside of pairs", [("base", "water")], None, BIG_ROADS, "missing in theme type pairs"
)  # type: ignore
def test_raw_wrong_parameters(
    theme_type_pairs: Any, pyarrow_filters: Any, hierarchy_filter: Any, message: str
) -> None:
    """Test if wrong combinations of parameters raise an error."""
    with pytest.raises(ValueError, match=message):
        convert_geometry_to_parquet_for_multiple_types(
            theme_type_pairs,
            GEOMETRY,
            release=TEST_RELEASE_VERSION,
            pyarrow_filters=pyarrow_filters,
            hierarchy_filter=hierarchy_filter,
        )


def test_wide_form_columns_are_filtered(test_release_version: str) -> None:
    """Test if the wide form keeps only selected columns and rows with the same values."""
    theme_type_pairs = [("transportation", "segment"), ("base", "infrastructure")]
    full_df = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet_for_multiple_types(
                theme_type_pairs, GEOMETRY, release=test_release_version
            )
        )
        .read()
        .to_pandas()
    )
    filtered_df = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet_for_multiple_types(
                theme_type_pairs,
                GEOMETRY,
                release=test_release_version,
                hierarchy_filter={**BIG_ROADS, "base": {"infrastructure": ["bridge"]}},
            )
        )
        .read()
        .to_pandas()
    )
    value_columns = [c for c in filtered_df.columns if c not in ("id", "geometry")]

    assert value_columns
    assert all(
        column.startswith(
            (
                "transportation|segment|road|primary",
                "transportation|segment|road|secondary",
                "base|infrastructure|bridge",
            )
        )
        for column in value_columns
    )
    assert filtered_df[value_columns].any(axis=1).all()

    expected_df = full_df[full_df[value_columns].any(axis=1)]
    assert set(filtered_df["id"]) == set(expected_df["id"])
    assert (
        filtered_df.set_index("id")[value_columns]
        .sort_index()
        .equals(expected_df.set_index("id")[value_columns].sort_index())
    )


def test_wide_form_single_type_places(test_release_version: str) -> None:
    """Test if the places filter matches alternate categories in the wide form."""
    with_alternates = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet(
                "places",
                "place",
                GEOMETRY,
                release=test_release_version,
                hierarchy_filter="restaurant",
            )
        )
        .read()
        .to_pandas()
    )
    primary_only = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet(
                "places",
                "place",
                GEOMETRY,
                release=test_release_version,
                hierarchy_filter="restaurant",
                places_use_primary_category_only=True,
            )
        )
        .read()
        .to_pandas()
    )

    for df in (with_alternates, primary_only):
        value_columns = [c for c in df.columns if c not in ("id", "geometry")]
        assert all(c.startswith("places|place|food_and_drink|restaurant") for c in value_columns)
        assert df[value_columns].any(axis=1).all()

    assert set(primary_only["id"]).issubset(with_alternates["id"])


def test_wide_form_groups(test_release_version: str) -> None:
    """Test if groups are saved as single columns, downloaded once and can overlap."""
    result_df = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet_for_all_types(
                GEOMETRY,
                release=test_release_version,
                hierarchy_filter={
                    "food": {"places": {"place": ["food_and_drink"]}},
                    "restaurants": {"places": {"place": ["restaurant"]}},
                    "big roads": BIG_ROADS,
                },
            )
        )
        .read()
        .to_pandas()
    )

    assert list(result_df.columns) == ["id", "geometry", "big roads", "food", "restaurants"]
    assert result_df[["big roads", "food", "restaurants"]].sum().gt(0).all()
    assert result_df[["big roads", "food", "restaurants"]].any(axis=1).all()
    assert (result_df["food"] | ~result_df["restaurants"]).all()
    assert not (result_df["food"] & result_df["big roads"]).any()


def test_wide_form_groups_with_hierarchy_depth() -> None:
    """Test if hierarchy depth can't be used with groups."""
    with pytest.raises(ValueError, match="Hierarchy depth"):
        convert_geometry_to_wide_form_parquet_for_all_types(
            GEOMETRY,
            release=TEST_RELEASE_VERSION,
            hierarchy_depth=1,
            hierarchy_filter={"roads": BIG_ROADS},
        )
