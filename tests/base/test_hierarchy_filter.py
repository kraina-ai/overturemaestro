"""Tests for the hierarchy filter."""

from functools import partial
from operator import itemgetter
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from parametrization import Parametrization as P
from shapely import box

from overturemaestro import data_downloader, hierarchy_index
from overturemaestro._exceptions import HierarchyDepthOutOfBoundsWarning
from overturemaestro.advanced_functions import (
    convert_bounding_box_to_wide_form_geodataframe_for_hierarchy_filter,
    convert_bounding_box_to_wide_form_parquet_for_hierarchy_filter,
    convert_geometry_to_wide_form_geodataframe_for_hierarchy_filter,
    convert_geometry_to_wide_form_parquet,
    convert_geometry_to_wide_form_parquet_for_all_types,
    convert_geometry_to_wide_form_parquet_for_hierarchy_filter,
    convert_geometry_to_wide_form_parquet_for_multiple_types,
    wide_form,
)
from overturemaestro.advanced_functions.poi import _build_places_hierarchy
from overturemaestro.advanced_functions.wide_form import (
    get_all_possible_column_names,
    get_wide_form_column_names,
)
from overturemaestro.functions import (
    convert_bounding_box_to_geodataframe_for_hierarchy_filter,
    convert_bounding_box_to_parquet_for_hierarchy_filter,
    convert_geometry_to_geodataframe,
    convert_geometry_to_geodataframe_for_hierarchy_filter,
    convert_geometry_to_parquet_for_hierarchy_filter,
    convert_geometry_to_parquet_for_multiple_types,
)
from overturemaestro.hierarchy_filter import (
    HierarchySelection,
    _get_category_paths,
    _to_path,
    apply_hierarchy_filter,
    hierarchy_filter_to_pyarrow_expression,
    hierarchy_filter_to_sql_condition,
    hierarchy_filter_to_sql_value,
    resolve_hierarchy_filter,
    resolve_single_hierarchy_filter,
)
from overturemaestro.hierarchy_index import (
    _generate_index_file,
    _list_theme_type_pairs,
    load_hierarchy_release_index,
)
from overturemaestro.release_index import get_available_theme_type_pairs
from tests.conftest import TEST_RELEASE_VERSION

# Monaco, bigger than the default test bounding box to have features in every tested category
GEOMETRY = box(7.416, 43.725, 7.4295, 43.7385)
BIG_ROADS = {"transportation": {"segment": {"road": ["primary", "secondary"]}}}
BIG_ROADS_SELECTION = HierarchySelection((("road", "primary"), ("road", "secondary")))
WHOLE_TYPE = HierarchySelection(((),))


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
    {("buildings", "building"): [WHOLE_TYPE], ("buildings", "building_part"): [WHOLE_TYPE]},
)  # type: ignore
@P.case("Type as string", {"base": "water"}, {("base", "water"): [WHOLE_TYPE]})  # type: ignore
@P.case(
    "Type outside of the wide form",
    {"divisions": {"division_boundary": ["region", {"country": "maritime"}]}},
    {
        ("divisions", "division_boundary"): [
            HierarchySelection((("region",), ("country", "maritime")))
        ]
    },
)  # type: ignore
@P.case("Type in list", {"base": ["water"]}, {("base", "water"): [WHOLE_TYPE]})  # type: ignore
@P.case("Type in dict", {"base": {"water": True}}, {("base", "water"): [WHOLE_TYPE]})  # type: ignore
@P.case(
    "Nested names",
    BIG_ROADS,
    {("transportation", "segment"): [BIG_ROADS_SELECTION]},
)  # type: ignore
@P.case(
    "List with strings and dicts",
    {"base": ["water", {"infrastructure": ["bridge"]}]},
    {
        ("base", "water"): [WHOLE_TYPE],
        ("base", "infrastructure"): [HierarchySelection((("bridge",),))],
    },
)  # type: ignore
@P.case(
    "Whole type overrides names",
    {"base": ["water", {"water": ["lake"]}]},
    {("base", "water"): [WHOLE_TYPE]},
)  # type: ignore
@P.case(
    "Places categories from any level are collapsed",
    {"places": {"place": ["food_and_drink", "restaurant", "pizza_restaurant"]}},
    {("places", "place"): [HierarchySelection((("food_and_drink",),))]},
)  # type: ignore
@P.case(
    "Groups are merged",
    {
        "food": {"places": {"place": ["food_and_drink"]}},
        "restaurants": {"places": {"place": ["restaurant"]}},
        "roads": BIG_ROADS,
    },
    {
        ("places", "place"): [HierarchySelection((("food_and_drink",),))],
        ("transportation", "segment"): [BIG_ROADS_SELECTION],
    },
)  # type: ignore
@P.case(
    "Nested cut off branch",
    {"transportation": {"segment": {"road": {"primary": {"link": False}}}}},
    {("transportation", "segment"): [HierarchySelection((), (("road", "primary", "link"),))]},
)  # type: ignore
@P.case(
    "Cut off branch inside a selected name",
    {"transportation": {"segment": {"road": {"primary": [True, {"link": False}]}}}},
    {
        ("transportation", "segment"): [
            HierarchySelection((("road", "primary"),), (("road", "primary", "link"),))
        ]
    },
)  # type: ignore
@P.case(
    "Cut off branches with a selected name on the same level",
    {"transportation": {"segment": {"road": ["primary", {"secondary": False}]}}},
    {
        ("transportation", "segment"): [
            HierarchySelection((("road", "primary"),), (("road", "secondary"),))
        ]
    },
)  # type: ignore
@P.case(
    "Cut off type",
    {"buildings": {"building_part": False}},
    {("buildings", "building"): [HierarchySelection()]},
)  # type: ignore
@P.case(
    "Cut off themes",
    dict.fromkeys(("addresses", "base", "buildings", "divisions", "places"), False),
    {
        ("transportation", "connector"): [HierarchySelection()],
        ("transportation", "segment"): [HierarchySelection()],
    },
)  # type: ignore
@P.case(
    "Cut off type in a selected theme",
    {"transportation": [True, {"segment": False}]},
    {("transportation", "connector"): [WHOLE_TYPE]},
)  # type: ignore
@P.case(
    "Cut off places category from any level",
    {"places": {"place": {"food_and_drink": True, "bar": False}}},
    {
        ("places", "place"): [
            HierarchySelection(
                (("food_and_drink",),),
                (("food_and_drink", "alcoholic_beverage_venue", "bar"),),
            )
        ]
    },
)  # type: ignore
@P.case(
    "Groups with different cut off branches aren't merged",
    {
        "all": {"places": {"place": ["food_and_drink"]}},
        "restaurants": {"places": {"place": ["restaurant"]}},
        "without_bars": {"places": {"place": {"food_and_drink": True, "bar": False}}},
    },
    {
        ("places", "place"): [
            HierarchySelection((("food_and_drink",),)),
            HierarchySelection(
                (("food_and_drink",),),
                (("food_and_drink", "alcoholic_beverage_venue", "bar"),),
            ),
        ]
    },
)  # type: ignore
def test_resolve_hierarchy_filter(hierarchy_filter: Any, expected: Any) -> None:
    """Test if the filter is resolved into paths per theme type pair."""
    assert resolve_hierarchy_filter(hierarchy_filter, release=TEST_RELEASE_VERSION) == expected


@P.parameters("hierarchy_filter", "message")  # type: ignore
@P.case("Empty", {}, "doesn't select anything")  # type: ignore
@P.case("Empty group", {"a": {"base": True}, "b": {}}, "doesn't select anything")  # type: ignore
@P.case("Everything cut off", {"places": {"place": False}}, "doesn't select anything")  # type: ignore
@P.case("Empty type", {"base": {"water": {}}}, "doesn't select anything")  # type: ignore
@P.case("False in list", {"base": [False]}, "Unsupported hierarchy filter value")  # type: ignore
@P.case(
    "Unknown cut off name",
    {"transportation": {"segment": {"road": {"primry": False}}}},
    "'primry' isn't under transportation/segment/road",
)  # type: ignore
@P.case(
    "Category selected inside a cut off branch",
    {"places": {"place": {"food_and_drink": False, "restaurant": True}}},
    "food_and_drink/restaurant can't be selected, because places/place/food_and_drink is cut off",
)  # type: ignore
@P.case(
    "Name selected inside a cut off type",
    {
        "transportation": [{"segment": False}, {"segment": {"road": "primary"}}],
        "base": "water",
    },
    "segment/road/primary can't be selected, because transportation/segment is cut off",
)  # type: ignore
@P.case(
    "Type both selected and cut off",
    {"transportation": ["segment", {"segment": False}], "base": "water"},
    "transportation/segment can't be selected, because transportation/segment is cut off",
)  # type: ignore
@P.case("Null", {"base": {"water": None}}, "Unsupported hierarchy filter value")  # type: ignore
@P.case("Number in list", {"base": ["water", 1]}, "Unsupported hierarchy filter value")  # type: ignore
@P.case("Wrong type", {"base": {"wrong_type": True}}, "isn't an available type")  # type: ignore
@P.case(
    "Themes mixed with groups",
    {"base": True, "group": {"buildings": True}},
    "either all themes or all group names",
)  # type: ignore
@P.case("Group without dict", {"group": True}, "'group' isn't a theme.*must be a dictionary")  # type: ignore
@P.case("Mistyped theme", {"bse": {"water": True}}, "'bse' isn't a theme.*'water' inside it")  # type: ignore
@P.case(
    "Mistyped theme in a group",
    {"group": {"base": True, "place": True}},
    "'group' isn't a theme.*'place' inside it",
)  # type: ignore
@P.case("List", ["base"], "must be a dictionary starting from a theme")  # type: ignore
@P.case("Text", "base", "must be a dictionary starting from a theme")  # type: ignore
@P.case("True", True, "must be a dictionary starting from a theme")  # type: ignore
@P.case("Skipped level", {"transportation": {"segment": ["primary"]}}, "isn't under")  # type: ignore
@P.case("Wrong parent", {"base": {"water": ["primary"]}}, "isn't under")  # type: ignore
@P.case(
    "Type without hierarchy",
    {"addresses": {"address": ["country"]}},
    "doesn't have a hierarchy",
)  # type: ignore
@P.case(
    "Unknown name outside of the wide form",
    {"divisions": {"division_boundary": ["city"]}},
    "'city' isn't under divisions/division_boundary",
)  # type: ignore
@P.case(
    "Nested places categories",
    {"places": {"place": {"food_and_drink": ["restaurant"]}}},
    "without nesting",
)  # type: ignore
@P.case("Unknown places category", {"places": {"place": ["eat_and_drink"]}}, "isn't a category")  # type: ignore
def test_wrong_hierarchy_filter(hierarchy_filter: Any, message: str) -> None:
    """Test if a wrong filter raises a readable error."""
    with pytest.raises(ValueError, match=message):
        resolve_hierarchy_filter(hierarchy_filter, release=TEST_RELEASE_VERSION)


@P.parameters("hierarchy_filter", "message")  # type: ignore
@P.case("List", ["base"], "must be a dictionary starting from a theme")  # type: ignore
@P.case("Mistyped theme", {"bse": True}, "'bse' isn't a theme.*must be a dictionary")  # type: ignore
@P.case(
    "Mistyped theme with types", {"bse": {"water": True}}, "'bse' isn't a theme.*'water' inside it"
)  # type: ignore
def test_wide_form_wrong_hierarchy_filter(hierarchy_filter: Any, message: str) -> None:
    """Test if the wide form, which resolves groups separately, raises the same errors."""
    with pytest.raises(ValueError, match=message):
        convert_geometry_to_wide_form_parquet_for_all_types(
            GEOMETRY, release=TEST_RELEASE_VERSION, hierarchy_filter=hierarchy_filter
        )


def test_divisions_hierarchy_filter() -> None:
    """Test if levels outside of the wide form are read from the data and filter it."""
    result = convert_geometry_to_geodataframe_for_hierarchy_filter(
        {"divisions": {"division_boundary": {"country": "land"}}},
        GEOMETRY,
        release=TEST_RELEASE_VERSION,
        verbosity_mode="silent",
    )["divisions", "division_boundary"]

    assert len(result) > 0
    assert set(zip(result["subtype"], result["class"])) == {("country", "land")}


def test_hierarchy_index_pairs() -> None:
    """Test if the hierarchy index is generated for all types."""
    assert _list_theme_type_pairs(TEST_RELEASE_VERSION) == get_available_theme_type_pairs(
        TEST_RELEASE_VERSION
    )


@P.parameters("theme_type_pair", "expected_columns")  # type: ignore
@P.case("With hierarchy", ("divisions", "division_boundary"), ["subtype", "class"])  # type: ignore
@P.case("Without hierarchy", ("transportation", "connector"), [])  # type: ignore
def test_hierarchy_index_generation(
    theme_type_pair: tuple[str, str], expected_columns: list[str], tmp_path: Path
) -> None:
    """Test if a generated index is the same as the loaded one."""
    index_path = tmp_path / "index.parquet"
    _generate_index_file(*theme_type_pair, TEST_RELEASE_VERSION, index_path)
    generated_index = pd.read_parquet(index_path)

    assert list(generated_index.columns) == expected_columns
    pd.testing.assert_frame_equal(
        generated_index,
        load_hierarchy_release_index(*theme_type_pair, TEST_RELEASE_VERSION),
    )


@P.parameters("skip_index_download")  # type: ignore
@P.case("Not published", False)  # type: ignore
@P.case("Skipped download", True)  # type: ignore
def test_hierarchy_index_single_type_generation(
    skip_index_download: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test if only the requested type is generated without a published index."""
    generated = []

    def _generate(theme: str, type: str, release: str, index_file_path: Path) -> None:
        generated.append((theme, type))
        pd.DataFrame({"subtype": ["a"]}).to_parquet(index_file_path)

    monkeypatch.setattr(
        hierarchy_index, "_get_global_hierarchy_release_cache_directory", lambda _: tmp_path
    )
    monkeypatch.setattr(
        hierarchy_index, "download_existing_hierarchy_release_index", lambda *_, **__: False
    )
    monkeypatch.setattr(hierarchy_index, "_generate_index_file", _generate)

    load_hierarchy_release_index(
        "base", "water", TEST_RELEASE_VERSION, skip_index_download=skip_index_download
    )
    assert generated == [("base", "water")]


def test_places_hierarchy() -> None:
    """Test if paths are found also for parents not used directly by any place."""
    hierarchy = _build_places_hierarchy(
        [["lodging", "hotel"], ["food", "restaurant", "pizzeria"]]
    )

    assert list(hierarchy.columns) == ["category", "1", "2", "3"]
    # missing levels are None or NaN, depending on the pandas version
    assert {category: _to_path(path) for category, *path in hierarchy.itertuples(index=False)} == {
        "food": ("food",),
        "restaurant": ("food", "restaurant"),
        "pizzeria": ("food", "restaurant", "pizzeria"),
        "lodging": ("lodging",),
        "hotel": ("lodging", "hotel"),
    }


def test_wide_form_levels_from_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if wide form levels depend only on the hierarchy index."""
    index = _build_places_hierarchy([("food", "restaurant"), ("lodging",)])
    monkeypatch.setattr(wide_form, "load_hierarchy_release_index", lambda **_: index.copy())

    column_names = partial(get_all_possible_column_names, TEST_RELEASE_VERSION, "places", "place")
    assert column_names() == [
        "places|place|food",
        "places|place|food|restaurant",
        "places|place|lodging",
    ]
    assert column_names(hierarchy_depth=1) == ["places|place|food", "places|place|lodging"]
    with pytest.warns(HierarchyDepthOutOfBoundsWarning):
        assert column_names(hierarchy_depth=3) == column_names()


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
        HierarchySelection((("food_and_drink", "restaurant"),)),
        TEST_RELEASE_VERSION,
        include_alternate_categories=include_alternate_categories,
    )

    assert ds.dataset(table).to_table(filter=expression)["id"].to_pylist() == expected_ids


@P.parameters("place_filter", "include_alternate_categories", "expected_ids")  # type: ignore
@P.case(
    "Whole type",
    {"bar": False},
    True,
    ["restaurant", "museum_with_bar", "museum_with_restaurant", "missing"],
)  # type: ignore
@P.case("Selected parent", {"food_and_drink": True, "bar": False}, False, ["restaurant"])  # type: ignore
@P.case(
    "Selected parent with alternates",
    {"food_and_drink": True, "bar": False},
    True,
    ["restaurant", "museum_with_bar", "museum_with_restaurant"],
)  # type: ignore
def test_cut_off_places(
    place_filter: Any, include_alternate_categories: bool, expected_ids: list[str]
) -> None:
    """Test if places are cut off by the primary category, the same way in PyArrow and DuckDB."""
    places = pa.table(
        {
            "id": ["restaurant", "bar", "museum_with_bar", "museum_with_restaurant", "missing"],
            "taxonomy": [
                {"primary": "restaurant", "alternates": None},
                {"primary": "bar", "alternates": ["restaurant"]},
                {"primary": "museum", "alternates": ["bar"]},
                {"primary": "museum", "alternates": ["bar", "restaurant"]},
                None,
            ],
        }
    )
    _, pyarrow_filters, resolved_filter = apply_hierarchy_filter(
        theme_type_pairs=None,
        pyarrow_filters=None,
        hierarchy_filter={"places": {"place": place_filter}},
        release=TEST_RELEASE_VERSION,
        include_alternate_categories=include_alternate_categories,
    )
    assert pyarrow_filters is not None
    pyarrow_result = ds.dataset(places).to_table(filter=pyarrow_filters[0])
    assert pyarrow_result["id"].to_pylist() == expected_ids

    [selection] = resolved_filter[("places", "place")]
    condition = hierarchy_filter_to_sql_condition(
        "places", "place", selection, TEST_RELEASE_VERSION, include_alternate_categories
    )
    duckdb_result = duckdb.sql(f"SELECT id FROM places WHERE {condition}").fetchall()
    assert [place_id for (place_id,) in duckdb_result] == expected_ids


@P.parameters("hierarchy_filter")  # type: ignore
@P.case("Theme", {"divisions": True, "base": "water"})  # type: ignore
@P.case("Theme in a group", {"group": {"divisions": True}})  # type: ignore
@P.case("Type", {"base": "bathymetry"})  # type: ignore
@P.case(
    "Theme with a cut off type", {"divisions": {"division_boundary": False}, "base": "water"}
)  # type: ignore
def test_wide_form_unsupported_type(hierarchy_filter: Any) -> None:
    """Test if types available only in the raw form raise a readable error in the wide form."""
    with pytest.raises(ValueError, match="isn't supported in the wide form"):
        convert_geometry_to_wide_form_parquet_for_all_types(
            GEOMETRY, release=TEST_RELEASE_VERSION, hierarchy_filter=hierarchy_filter
        )


@P.parameters("theme_filter")  # type: ignore
@P.case("Single type", {"addresses": {"address": False}})  # type: ignore
@P.case(
    "Part of a type before the whole type",
    {
        "divisions": [
            {"division_boundary": {"country": False}},
            {"division": False, "division_area": False, "division_boundary": False},
        ]
    },
)  # type: ignore
def test_cut_off_all_types_of_unsupported_theme(theme_filter: Any) -> None:
    """Test if a theme outside of the scope can have all of its types cut off."""
    assert resolve_hierarchy_filter(
        {**theme_filter, "base": "water"},
        release=TEST_RELEASE_VERSION,
        theme_type_pairs_scope=[("base", "water")],
    ) == {("base", "water"): [HierarchySelection(((),))]}


@P.parameters("hierarchy_filter", "filter_without_cut_off")  # type: ignore
@P.case("Theme", {"divisions": False, "base": "water"}, {"base": "water"})  # type: ignore
@P.case(
    "Type", {"buildings": [True, {"building_part": False}]}, {"buildings": True}
)  # type: ignore
def test_wide_form_cut_off_unsupported_type(
    hierarchy_filter: Any, filter_without_cut_off: Any
) -> None:
    """Test if types available only in the raw form can be cut off in the wide form."""
    result, expected = (
        pd.read_parquet(
            convert_geometry_to_wide_form_parquet_for_all_types(
                GEOMETRY,
                release=TEST_RELEASE_VERSION,
                hierarchy_filter=single_filter,
                ignore_cache=True,
            )
        )
        for single_filter in (hierarchy_filter, filter_without_cut_off)
    )
    assert not result.empty
    pd.testing.assert_frame_equal(result, expected)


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


def test_cut_off_branches(test_release_version: str) -> None:
    """Test if only the cut off names are missing and features without a name are kept."""
    download = partial(
        convert_geometry_to_parquet_for_multiple_types,
        [("transportation", "segment")],
        GEOMETRY,
        release=test_release_version,
    )
    segments = pq.ParquetFile(download()[0]).read(columns=["id", "subtype", "class", "subclass"])
    df = segments.to_pandas().set_index("id")
    is_road, is_link = df["subtype"] == "road", df["subclass"] == "link"
    is_primary, is_secondary = df["class"] == "primary", df["class"] == "secondary"

    without_primary_links: Any = {"road": {"primary": [True, {"link": False}]}}
    assert (is_primary & is_link).any()
    assert set(
        pq.ParquetFile(
            download(hierarchy_filter={"transportation": {"segment": without_primary_links}})[0]
        )
        .read(columns=["id"])["id"]
        .to_pylist()
    ) == set(df[is_primary & ~is_link].index)

    # all filters are checked on the downloaded data
    filters: list[tuple[Any, pd.Series]] = [
        (without_primary_links, is_primary & ~is_link),
        ({"road": {"primary": {"link": False}}}, ~(is_primary & is_link)),
        ({"road": [True, {"primary": {"link": False}}]}, is_road & ~(is_primary & is_link)),
        (
            {"road": ["primary", {"secondary": [True, {"link": False}]}]},
            is_primary | is_secondary & ~is_link,
        ),
        ({"road": ["primary", {"secondary": {"link": False}}]}, is_primary),
        ({"road": ["primary", {"secondary": False}]}, is_primary),
        ({"road": {"primary": False, "secondary": False}}, ~is_primary & ~is_secondary),
        ({"road": False}, ~is_road),
    ]
    for segment_filter, is_expected in filters:
        _, pyarrow_filters, resolved_filter = apply_hierarchy_filter(
            theme_type_pairs=None,
            pyarrow_filters=None,
            hierarchy_filter={"transportation": {"segment": segment_filter}},
            release=test_release_version,
            include_alternate_categories=False,
        )
        assert pyarrow_filters is not None
        pyarrow_result = ds.dataset(segments).to_table(filter=pyarrow_filters[0])

        [selection] = resolved_filter[("transportation", "segment")]
        condition = hierarchy_filter_to_sql_condition(
            "transportation", "segment", selection, test_release_version, False
        )
        duckdb_result = duckdb.sql(f"SELECT id FROM segments WHERE {condition}").fetchall()

        expected_ids = df[is_expected].index.to_list()
        assert expected_ids
        assert pyarrow_result["id"].to_pylist() == expected_ids
        assert sorted(duckdb_result) == sorted((segment_id,) for segment_id in expected_ids)


def test_cut_off_places_category(test_release_version: str) -> None:
    """Test if places are removed by the primary category, without changing other values."""
    cut_off_categories = _descendant_categories("vehicle_service")
    all_places = convert_geometry_to_geodataframe(
        "places", "place", GEOMETRY, release=test_release_version
    )
    primary_categories = all_places["taxonomy"].str.get("primary")
    place_filter = {"vehicle_service": False}

    places = convert_geometry_to_geodataframe(
        "places",
        "place",
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter=place_filter,
    )
    assert primary_categories.isna().any()
    assert set(places.index) == set(all_places[~primary_categories.isin(cut_off_categories)].index)

    for hierarchy_depth in (1, "auto"):
        full_df, filtered_df = (
            pq.ParquetFile(
                convert_geometry_to_wide_form_parquet(
                    "places",
                    "place",
                    GEOMETRY,
                    release=test_release_version,
                    hierarchy_depth=hierarchy_depth,
                    hierarchy_filter=wide_form_filter,
                    include_all_possible_columns=True,
                )
            )
            .read()
            .to_pandas()
            .set_index("id")
            .drop(columns="geometry")
            .sort_index()
            for wide_form_filter in (None, place_filter)
        )
        assert len(filtered_df) < len(full_df)
        assert filtered_df.equals(full_df[full_df.index.isin(places.index)])


def test_wide_form_cut_off_branch(test_release_version: str) -> None:
    """Test if cut off names remove features from columns and groups, but keep the columns."""
    without_links = {
        "transportation": {"segment": {"road": {"secondary": [True, {"link": False}]}}}
    }
    secondary = "transportation|segment|road|secondary"

    def _load(hierarchy_filter: Any, **kwargs: Any) -> pd.DataFrame:
        path = convert_geometry_to_wide_form_parquet_for_all_types(
            GEOMETRY, release=test_release_version, hierarchy_filter=hierarchy_filter, **kwargs
        )
        return pq.ParquetFile(path).read().to_pandas().set_index("id").drop(columns="geometry")

    all_roads = _load({"transportation": {"segment": {"road": "secondary"}}}, hierarchy_depth=None)
    assert list(all_roads.columns) == [secondary, f"{secondary}|link"]
    links = set(all_roads[all_roads[f"{secondary}|link"]].index)
    assert links

    for hierarchy_depth, expected_columns in (
        ("auto", [secondary]),
        (None, [secondary, f"{secondary}|link"]),
    ):
        roads = _load(
            without_links, hierarchy_depth=hierarchy_depth, include_all_possible_columns=True
        )
        assert list(roads.columns) == expected_columns
        assert roads[secondary].all()
        assert set(roads.index) == set(all_roads.index) - links

    # links are downloaded for the second group, but they can't be used in the first one
    groups = _load({"without_links": without_links, "big_roads": BIG_ROADS})
    assert links.issubset(groups.index)
    assert set(groups["without_links"].dropna()) == {secondary}
    assert set(groups["without_links"].dropna().index) == set(roads.index)

    detailed_groups = _load(
        {"without_links": without_links, "big_roads": BIG_ROADS}, hierarchy_depth=None
    )
    assert f"{secondary}|link" in set(detailed_groups["big_roads"])
    assert detailed_groups["without_links"].equals(groups["without_links"])


@P.parameters("hierarchy_filter")  # type: ignore
@P.case("Type", {"base": {"water": False, "land": True}})  # type: ignore
@P.case("Theme", {"base": False, "buildings": True})  # type: ignore
def test_cut_off_theme_type_pair(hierarchy_filter: Any) -> None:
    """Test if a cut off type isn't downloaded whole like the pairs missing in the filter."""
    with pytest.raises(ValueError, match="base/water is given in theme type pairs"):
        apply_hierarchy_filter(
            theme_type_pairs=[
                ("base", "water"),
                ("base", "land"),
                ("buildings", "building"),
                ("buildings", "building_part"),
            ],
            pyarrow_filters=None,
            hierarchy_filter=hierarchy_filter,
            release=TEST_RELEASE_VERSION,
            include_alternate_categories=False,
        )


def test_raw_places_filter_selects_descendants(test_release_version: str) -> None:
    """Test if a places category selects all its descendants by the primary category."""
    places = convert_geometry_to_geodataframe(
        "places",
        "place",
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter=["food_and_drink"],
    )
    primary_categories = set(places["taxonomy"].apply(itemgetter("primary")))

    assert len(primary_categories) > 1
    assert primary_categories.issubset(_descendant_categories("food_and_drink"))


def test_raw_theme_type_pairs_from_filter(test_release_version: str) -> None:
    """Test if theme type pairs are taken from the filter."""
    result_paths = convert_geometry_to_parquet_for_multiple_types(
        None,
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter=BIG_ROADS | {"base": {"water": True}},
    )

    assert [path.parts[-3:-1] for path in result_paths] == [
        ("theme=transportation", "type=segment"),
        ("theme=base", "type=water"),
    ]


def test_raw_functions_for_hierarchy_filter(test_release_version: str) -> None:
    """Test if functions using only a filter return results per theme type pair."""
    hierarchy_filter = BIG_ROADS | {"base": {"water": True}}
    bbox = GEOMETRY.bounds
    pairs = [("transportation", "segment"), ("base", "water")]
    expected_paths = convert_geometry_to_parquet_for_multiple_types(
        pairs, GEOMETRY, release=test_release_version, hierarchy_filter=hierarchy_filter
    )

    paths = convert_geometry_to_parquet_for_hierarchy_filter(
        hierarchy_filter, GEOMETRY, release=test_release_version
    )
    assert list(paths.items()) == list(zip(pairs, expected_paths))
    assert paths == convert_bounding_box_to_parquet_for_hierarchy_filter(
        hierarchy_filter, bbox, release=test_release_version
    )

    for result in (
        convert_geometry_to_geodataframe_for_hierarchy_filter(
            hierarchy_filter, GEOMETRY, release=test_release_version
        ),
        convert_bounding_box_to_geodataframe_for_hierarchy_filter(
            hierarchy_filter, bbox, release=test_release_version
        ),
    ):
        assert list(result) == pairs
        assert set(result["transportation", "segment"]["class"]) == {"primary", "secondary"}
        assert len(result["base", "water"]) > 0


def test_wide_form_functions_for_hierarchy_filter(test_release_version: str) -> None:
    """Test if functions using only a filter return the same single result."""
    hierarchy_filter = BIG_ROADS | {"base": {"water": True}}
    bbox = GEOMETRY.bounds
    path = convert_geometry_to_wide_form_parquet_for_hierarchy_filter(
        hierarchy_filter, GEOMETRY, release=test_release_version
    )

    assert path == convert_geometry_to_wide_form_parquet_for_all_types(
        GEOMETRY, release=test_release_version, hierarchy_filter=hierarchy_filter
    )
    assert path == convert_bounding_box_to_wide_form_parquet_for_hierarchy_filter(
        hierarchy_filter, bbox, release=test_release_version
    )

    for result in (
        convert_geometry_to_wide_form_geodataframe_for_hierarchy_filter(
            hierarchy_filter, GEOMETRY, release=test_release_version
        ),
        convert_bounding_box_to_wide_form_geodataframe_for_hierarchy_filter(
            hierarchy_filter, bbox, release=test_release_version
        ),
    ):
        assert list(result.drop(columns="geometry").columns) == [
            "base|water",
            "transportation|segment|road|primary",
            "transportation|segment|road|secondary",
        ]
        assert result.drop(columns="geometry").any().all()


@P.parameters("theme_type_pairs", "pyarrow_filters", "hierarchy_filter", "message")  # type: ignore
@P.case("Nothing", None, None, None, "Theme type pairs are required")  # type: ignore
@P.case("Pyarrow filters without pairs", None, [None], BIG_ROADS, "require theme type pairs")  # type: ignore
@P.case(
    "Filter outside of pairs", [("base", "water")], None, BIG_ROADS, "missing in theme type pairs"
)  # type: ignore
@P.case(
    "Wrong pyarrow filters key",
    [("base", "water")],
    {("base", "watr"): None},
    None,
    r"available in release .*, got \('base', 'watr'\)",
)  # type: ignore
@P.case(
    "Wrong pyarrow filters key without pairs", None, {"base": None}, BIG_ROADS, "got 'base'"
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


def test_pyarrow_filters_dictionary() -> None:
    """Test if a dictionary is matched to theme type pairs the same way as a list."""
    pairs = [("base", "water"), ("base", "infrastructure")]
    is_bridge = pc.field("class") == "bridge"

    def _get_filters(theme_type_pairs: Any, pyarrow_filters: Any, hierarchy_filter: Any) -> str:
        return str(
            apply_hierarchy_filter(
                theme_type_pairs,
                pyarrow_filters,
                hierarchy_filter,
                release=TEST_RELEASE_VERSION,
                include_alternate_categories=False,
            )[:2]
        )

    for hierarchy_filter in (None, {"base": {"infrastructure": "bridge"}}):
        for filters_dict, filters_list in (
            ({("base", "infrastructure"): is_bridge}, [None, is_bridge]),
            ({("places", "place"): is_bridge}, [None, None]),
            ({}, [None, None]),
        ):
            assert _get_filters(pairs, filters_dict, hierarchy_filter) == _get_filters(
                pairs, filters_list, hierarchy_filter
            )

    # without theme type pairs, the ones from the hierarchy filter are used
    names = {"base": ["water", "infrastructure"]}
    assert _get_filters(None, {("base", "infrastructure"): is_bridge}, names) == _get_filters(
        pairs, [None, is_bridge], names
    )


def test_pyarrow_filters_dictionary_for_hierarchy_filter(test_release_version: str) -> None:
    """Test if only the given type is additionally filtered, in the raw and wide form."""
    hierarchy_filter = {"base": {"water": True, "infrastructure": True}}
    pyarrow_filters = {
        ("base", "infrastructure"): pc.field("class") == "bridge",
        ("places", "place"): pc.field("confidence") > 0.9,
    }
    full, filtered = (
        convert_geometry_to_geodataframe_for_hierarchy_filter(
            hierarchy_filter, GEOMETRY, release=test_release_version, pyarrow_filters=filters
        )
        for filters in (None, pyarrow_filters)
    )
    is_bridge = full["base", "infrastructure"]["class"] == "bridge"
    assert is_bridge.any() and not is_bridge.all()
    assert list(filtered) == [("base", "water"), ("base", "infrastructure")]
    assert set(filtered["base", "infrastructure"].index) == set(is_bridge[is_bridge].index)
    assert set(filtered["base", "water"].index) == set(full["base", "water"].index)

    wide_form = convert_geometry_to_wide_form_geodataframe_for_hierarchy_filter(
        hierarchy_filter, GEOMETRY, release=test_release_version, pyarrow_filters=pyarrow_filters
    )
    assert set(wide_form[wide_form["base|infrastructure"]].index) == set(is_bridge[is_bridge].index)
    assert set(wide_form[wide_form["base|water"]].index) == set(full["base", "water"].index)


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
                hierarchy_depth=[3, 2],
                hierarchy_filter=BIG_ROADS | {"base": {"infrastructure": ["bridge"]}},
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
        assert value_columns == ["places|place|food_and_drink|restaurant"]
        assert df[value_columns].any(axis=1).all()

    assert set(primary_only["id"]).issubset(with_alternates["id"])


def test_wide_form_depth_from_filter(test_release_version: str) -> None:
    """Test if columns end at the selected names, with mixed depths within a single type."""
    # same file name parameters without the filter, so the results can't share the cache
    whole_type_path = convert_geometry_to_wide_form_parquet(
        "base", "water", GEOMETRY, release=test_release_version
    )
    filtered_path = convert_geometry_to_wide_form_parquet(
        "base", "water", GEOMETRY, release=test_release_version, hierarchy_filter=True
    )
    assert whole_type_path != filtered_path
    assert pq.ParquetFile(filtered_path).schema_arrow.names == ["id", "geometry", "base|water"]

    def _load(**kwargs: Any) -> Any:
        path = convert_geometry_to_wide_form_parquet_for_all_types(
            GEOMETRY,
            release=test_release_version,
            hierarchy_filter={
                "base": {"water": True, "infrastructure": ["bridge", "aerialway"]},
                "transportation": {"segment": ["rail", {"road": ["primary", "secondary"]}]},
                "places": {"place": ["food_and_drink", "hotel"]},
            },
            **kwargs,
        )
        return pq.ParquetFile(path).read().to_pandas().set_index("id").drop(columns="geometry")

    result_df = _load()
    assert list(result_df.columns) == [
        "base|infrastructure|aerialway",
        "base|infrastructure|bridge",
        "base|water",
        "places|place|food_and_drink",
        "places|place|lodging|hotel",
        "transportation|segment|rail",
        "transportation|segment|road|primary",
        "transportation|segment|road|secondary",
    ]
    assert result_df.any(axis=1).all()

    # every column is a union of the full depth columns below it
    full_df = _load(hierarchy_depth=None).loc[result_df.index]
    assert len(full_df.columns) > len(result_df.columns)
    for column in result_df.columns:
        children = [c for c in full_df.columns if c == column or c.startswith(f"{column}|")]
        assert result_df[column].equals(full_df[children].any(axis=1)), column

    # only columns without any feature are removed
    pruned_df = _load(include_all_possible_columns=False)
    assert not result_df["base|infrastructure|aerialway"].any()
    assert list(pruned_df.columns) == [c for c in result_df.columns if result_df[c].any()]


@P.parameters("hierarchy_filter", "hierarchy_depth", "column_prefix")  # type: ignore
@P.case("Subtype", "residential", 1, "buildings|building|residential")  # type: ignore
@P.case("Subtype with classes", "residential", 2, "buildings|building|residential")  # type: ignore
@P.case(
    "Class above its level", {"residential": "apartments"}, 1, "buildings|building|residential"
)  # type: ignore
@P.case(
    "Class", {"residential": "apartments"}, 2, "buildings|building|residential|apartments"
)  # type: ignore
@P.case("Whole type", True, 1, "buildings|building")  # type: ignore
def test_wide_form_columns_with_empty_levels(
    test_release_version: str, hierarchy_filter: Any, hierarchy_depth: int, column_prefix: str
) -> None:
    """Test if columns of features without a subtype or a class are kept only when selected."""
    path = convert_geometry_to_wide_form_parquet(
        "buildings",
        "building",
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter=hierarchy_filter,
        hierarchy_depth=hierarchy_depth,
    )
    expected_columns = [
        column
        for column in get_all_possible_column_names(
            test_release_version, "buildings", "building", hierarchy_depth=hierarchy_depth
        )
        if column.startswith(column_prefix)
    ]
    assert column_prefix in expected_columns
    assert pq.ParquetFile(path).schema_arrow.names == ["id", "geometry", *expected_columns]


@P.parameters("excluded")  # type: ignore
@P.case("Selected", False)  # type: ignore
@P.case("Cut off", True)  # type: ignore
def test_cache_path_of_long_filters(excluded: bool) -> None:
    """Test if filters different only in the middle of a long list have different paths."""
    values = [f"category_{idx:03}" for idx in range(100)]
    expressions = [
        pc.field("category").isin(names) for names in (values, values[:50] + values[51:])
    ]
    if excluded:
        expressions = [~expression for expression in expressions]

    raw_paths = {
        data_downloader._generate_result_file_path(
            TEST_RELEASE_VERSION, "places", "place", GEOMETRY, expression, None, True
        )
        for expression in expressions
    }
    wide_form_paths = {
        wide_form._generate_result_file_path(
            TEST_RELEASE_VERSION, [("places", "place")], GEOMETRY, True, None, [expression], True
        )
        for expression in expressions
    }
    assert len(raw_paths) == len(wide_form_paths) == 2


def test_wide_form_depth_list_with_filter(test_release_version: str) -> None:
    """Test if an explicit depth is used only for its type and others follow the filter."""
    path = convert_geometry_to_wide_form_parquet_for_multiple_types(
        [("transportation", "segment"), ("base", "infrastructure"), ("base", "water")],
        GEOMETRY,
        release=test_release_version,
        hierarchy_depth=[1, "auto", 0],
        hierarchy_filter=BIG_ROADS | {"base": {"infrastructure": ["bridge"]}},
    )
    assert pq.ParquetFile(path).schema_arrow.names == [
        "id",
        "geometry",
        "base|infrastructure|bridge",
        "base|water",
        "transportation|segment|road",
    ]


def test_wide_form_groups(test_release_version: str) -> None:
    """Test if groups are saved as columns with matching names and can overlap."""
    result_df = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet_for_all_types(
                GEOMETRY,
                release=test_release_version,
                hierarchy_filter={
                    "food": {"places": {"place": ["food_and_drink"]}},
                    "restaurants": {"places": {"place": ["restaurant"]}},
                    "mixed": BIG_ROADS | {"base": {"water": True}},
                },
            )
        )
        .read()
        .to_pandas()
    )
    groups = ["food", "mixed", "restaurants"]

    assert list(result_df.columns) == ["id", "geometry", *groups]
    assert result_df[groups].notna().any(axis=1).all()
    assert {group: set(result_df[group].dropna()) for group in groups} == {
        "food": {"places|place|food_and_drink"},
        "mixed": {
            "base|water",
            "transportation|segment|road|primary",
            "transportation|segment|road|secondary",
        },
        "restaurants": {"places|place|food_and_drink|restaurant"},
    }
    assert (result_df["food"].notna() | result_df["restaurants"].isna()).all()
    assert not (result_df["food"].notna() & result_df["mixed"].notna()).any()


def test_wide_form_groups_skip_unused_types(test_release_version: str) -> None:
    """Test if given types missing in all groups don't add features without any value."""
    result_df = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet_for_multiple_types(
                [("base", "water"), ("base", "infrastructure"), ("transportation", "segment")],
                GEOMETRY,
                release=test_release_version,
                pyarrow_filters=[None, pc.field("class") == "bridge", None],
                # quotes have to be escaped in every query
                hierarchy_filter={
                    'my "bridges"': {"base": {"infrastructure": "bridge"}},
                    "roads": BIG_ROADS,
                },
            )
        )
        .read()
        .to_pandas()
        .set_index("id")
        .drop(columns="geometry")
    )
    assert list(result_df.columns) == ['my "bridges"', "roads"]
    assert result_df.notna().any().all()
    assert result_df.notna().any(axis=1).all()


@P.parameters("group_names")  # type: ignore
@P.case("Index", ["id"])  # type: ignore
@P.case("Geometry", ["Geometry"])  # type: ignore
@P.case("Letter case", ["food", "Food"])  # type: ignore
@P.case("Empty", [""])  # type: ignore
def test_wide_form_wrong_group_names(group_names: list[str]) -> None:
    """Test if group names that can't be used as columns raise an error."""
    with pytest.raises(ValueError, match="can't be used as a group name"):
        convert_geometry_to_wide_form_parquet_for_all_types(
            GEOMETRY,
            release=TEST_RELEASE_VERSION,
            hierarchy_filter={name: {"base": "water"} for name in group_names},
        )


def test_wide_form_single_type_group(test_release_version: str) -> None:
    """Test if a group without any feature is saved as an empty text column."""
    path = convert_geometry_to_wide_form_parquet(
        "base", "infrastructure", GEOMETRY, release=test_release_version, hierarchy_filter="bridge"
    )
    assert pq.ParquetFile(path).metadata.num_rows > 0

    path = convert_geometry_to_wide_form_parquet_for_all_types(
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter={
            "bridges": {"base": {"infrastructure": "bridge"}},
            "aerialways": {"base": {"infrastructure": "aerialway"}},
        },
    )
    result_df = pq.ParquetFile(path).read().to_pandas()
    assert set(result_df["bridges"]) == {"base|infrastructure|bridge"}
    assert result_df["aerialways"].isna().all()
    assert pq.ParquetFile(path).schema_arrow.field("aerialways").type == pa.string()


@P.parameters("include_alternate_categories", "expected")  # type: ignore
@P.case("Primary only", False, ["bar", "restaurant", None, None])  # type: ignore
@P.case("With alternates", True, ["bar", "restaurant", "restaurant", None])  # type: ignore
def test_first_matching_name(include_alternate_categories: bool, expected: list[Any]) -> None:
    """Test if the primary category goes first, then the order of names from the filter."""
    places = pa.table(  # noqa: F841
        {
            "taxonomy": [
                {"primary": "bar", "alternates": ["restaurant"]},
                {"primary": "pizza_restaurant", "alternates": ["bar"]},
                {"primary": "museum", "alternates": ["bar", "restaurant"]},
                {"primary": "museum", "alternates": None},
            ]
        }
    )
    selection = resolve_single_hierarchy_filter(
        {"places": {"place": ["restaurant", "bar"]}}, release=TEST_RELEASE_VERSION
    )[("places", "place")]
    value = hierarchy_filter_to_sql_value(
        "places", "place", selection, TEST_RELEASE_VERSION, include_alternate_categories
    )
    result = duckdb.sql(f"SELECT {value} AS name FROM places").fetchall()

    assert [name and name.split("|")[-1] for (name,) in result] == expected


def test_wide_form_default_depth_without_filter(test_release_version: str) -> None:
    """Test if the automatic depth without a filter is the same as all available columns."""
    paths = {
        convert_geometry_to_wide_form_parquet(
            "base", "infrastructure", GEOMETRY, release=test_release_version, **kwargs
        )
        for kwargs in ({}, {"hierarchy_depth": "auto"}, {"hierarchy_depth": None})
    }
    assert len(paths) == 1
    assert pq.ParquetFile(paths.pop()).schema_arrow.names[2:] == get_all_possible_column_names(
        release=test_release_version, theme="base", type="infrastructure"
    )


@P.parameters("hierarchy_depth")  # type: ignore
@P.case("All columns", None)  # type: ignore
@P.case("Number", 2)  # type: ignore
def test_wide_form_filter_does_not_share_cache(
    hierarchy_depth: Any, test_release_version: str
) -> None:
    """Test if an equivalent pyarrow filter, which keeps all columns, has a separate result."""
    kwargs: dict[str, Any] = {"release": test_release_version, "hierarchy_depth": hierarchy_depth}
    pyarrow_path = convert_geometry_to_wide_form_parquet(
        "base",
        "infrastructure",
        GEOMETRY,
        pyarrow_filters=pc.field("subtype") == "bridge",
        **kwargs,
    )
    hierarchy_path = convert_geometry_to_wide_form_parquet(
        "base", "infrastructure", GEOMETRY, hierarchy_filter="bridge", **kwargs
    )
    pyarrow_columns = pq.ParquetFile(pyarrow_path).schema_arrow.names[2:]
    hierarchy_columns = pq.ParquetFile(hierarchy_path).schema_arrow.names[2:]

    assert hierarchy_columns == [
        c for c in pyarrow_columns if c.startswith("base|infrastructure|bridge")
    ]
    assert len(hierarchy_columns) < len(pyarrow_columns)


def test_wide_form_without_empty_columns(test_release_version: str) -> None:
    """Test if only names with any feature are kept without all possible columns."""
    subtypes = sorted(
        {
            column.split("|")[2]
            for column in get_all_possible_column_names(
                release=test_release_version, theme="base", type="infrastructure"
            )
        }
    )
    all_df, used_df = (
        pq.ParquetFile(
            convert_geometry_to_wide_form_parquet(
                "base",
                "infrastructure",
                GEOMETRY,
                release=test_release_version,
                hierarchy_filter=subtypes,
                include_all_possible_columns=include_all_possible_columns,
            )
        )
        .read()
        .to_pandas()
        .drop(columns=["id", "geometry"])
        for include_all_possible_columns in (True, False)
    )
    assert len(all_df.columns) == len(subtypes)
    assert list(used_df.columns) == [column for column in all_df if all_df[column].any()]
    assert 0 < len(used_df.columns) < len(subtypes)


def test_wide_form_wrong_depth() -> None:
    """Test if an unknown depth name raises an error."""
    with pytest.raises(ValueError, match="must be a number, 'auto' or None"):
        convert_geometry_to_wide_form_parquet(
            "base",
            "water",
            GEOMETRY,
            release=TEST_RELEASE_VERSION,
            hierarchy_depth="all",  # type: ignore[call-overload]
        )


@P.parameters("depth", "expected")  # type: ignore
@P.case(
    "Deeper than the filter",
    3,
    ["casino", "gaming_venue", "gaming_venue", "casino", "museum", None],
)  # type: ignore
@P.case(
    "Shallower than the filter",
    1,
    ["arts_and_entertainment"] * 5 + [None],
)  # type: ignore
@P.case(
    "Same as in the filter",
    2,
    ["gaming_venue", "gaming_venue", "gaming_venue", "gaming_venue", "museum", None],
)  # type: ignore
def test_group_value_with_depth(depth: int, expected: list[Any]) -> None:
    """Test if the most detailed name is used, with the same order of matching as without depth."""
    places = pa.table(  # noqa: F841
        {
            "taxonomy": [
                {"primary": "casino", "alternates": ["museum"]},
                {"primary": "gaming_venue", "alternates": None},
                # a more detailed alternate category doesn't replace the primary one
                {"primary": "gaming_venue", "alternates": ["casino"]},
                # the order from the filter goes first, then the most detailed name
                {"primary": "hotel", "alternates": ["museum", "gaming_venue", "casino"]},
                {"primary": "hotel", "alternates": ["museum"]},
                # names below the same parent as in the filter aren't matched
                {"primary": "theatre_venue", "alternates": None},
            ]
        }
    )
    pair = ("places", "place")
    assert "theatre_venue" in _descendant_categories("arts_and_entertainment")
    [selection] = resolve_hierarchy_filter(
        {"places": {"place": ["gaming_venue", "museum"]}}, release=TEST_RELEASE_VERSION
    )[pair]
    value = hierarchy_filter_to_sql_value(
        *pair,
        selection,
        TEST_RELEASE_VERSION,
        include_alternate_categories=True,
        depth=depth,
    )
    result = duckdb.sql(f"SELECT {value} AS name FROM places").fetchall()

    assert [name and name.split("|")[-1] for (name,) in result] == expected


@P.parameters("depth", "expected")  # type: ignore
@P.case("Class", 2, ["|residential|apartments", "|residential", ""])  # type: ignore
@P.case("Subtype", 1, ["|residential", "|residential", ""])  # type: ignore
@P.case("Type", 0, ["", "", ""])  # type: ignore
def test_whole_type_group_value_with_depth(depth: int, expected: list[str]) -> None:
    """Test if a whole type keeps features without any names."""
    buildings = pa.table(  # noqa: F841
        {"subtype": ["residential", "residential", None], "class": ["apartments", None, None]}
    )
    pair = ("buildings", "building")
    value = hierarchy_filter_to_sql_value(
        *pair, HierarchySelection(), TEST_RELEASE_VERSION, True, depth=depth
    )
    result = duckdb.sql(f"SELECT {value} AS name FROM buildings").fetchall()

    assert [name for (name,) in result] == [f"buildings|building{suffix}" for suffix in expected]


@P.parameters("place_filter", "expected")  # type: ignore
@P.case(
    "Selected parent", {"food_and_drink": True, "bar": False}, ["restaurant", None, "bar", None]
)  # type: ignore
@P.case("Whole type", {"bar": False}, ["restaurant", None, "museum", "place"])  # type: ignore
def test_cut_off_group_value_with_depth(place_filter: Any, expected: list[Any]) -> None:
    """Test if cut off places don't have a name, but alternate categories are still used."""
    places = pa.table(  # noqa: F841
        {
            "taxonomy": [
                {"primary": "restaurant", "alternates": ["bar"]},
                {"primary": "bar", "alternates": ["restaurant"]},
                {"primary": "museum", "alternates": ["bar"]},
                None,
            ]
        }
    )
    pair = ("places", "place")
    hierarchy_filter = {"places": {"place": place_filter}}
    [selection] = resolve_hierarchy_filter(hierarchy_filter, release=TEST_RELEASE_VERSION)[pair]
    value = hierarchy_filter_to_sql_value(*pair, selection, TEST_RELEASE_VERSION, True, depth=3)
    names = [name for (name,) in duckdb.sql(f"SELECT {value} AS name FROM places").fetchall()]
    possible_names = get_wide_form_column_names(
        {"group": hierarchy_filter}, TEST_RELEASE_VERSION, hierarchy_depth=3
    )

    assert [name and name.split("|")[-1] for name in names] == expected
    assert isinstance(possible_names, dict)
    # features without any category aren't in the index
    assert set(names) - {None, "places|place"} <= set(possible_names["group"])
    assert any(name.endswith("|bar") for name in possible_names["group"]) == ("bar" in expected)


def test_wide_form_groups_with_hierarchy_depth(test_release_version: str) -> None:
    """Test if depth changes only the names in groups, limited to the possible ones."""
    hierarchy_filter: Any = {
        "leisure": {"places": {"place": ["gaming_venue", "museum", "food_and_drink"]}},
        "traffic": {"base": {"infrastructure": {"barrier": True}}} | BIG_ROADS,
    }

    def _load(hierarchy_depth: Any) -> tuple[Path, pd.DataFrame]:
        path = convert_geometry_to_wide_form_parquet_for_hierarchy_filter(
            hierarchy_filter,
            GEOMETRY,
            release=test_release_version,
            hierarchy_depth=hierarchy_depth,
        )
        return path, pq.ParquetFile(path).read().to_pandas().set_index("id").sort_index()

    auto_path, auto_df = _load("auto")
    depths = [None, 3, {("places", "place"): 3}, 1, 0]
    paths = {auto_path}
    for hierarchy_depth in depths:
        path, result_df = _load(hierarchy_depth)
        paths.add(path)
        possible_names = get_wide_form_column_names(
            hierarchy_filter, test_release_version, hierarchy_depth=hierarchy_depth
        )
        assert isinstance(possible_names, dict)

        assert result_df.index.equals(auto_df.index)
        for group in hierarchy_filter:
            values, auto_values = result_df[group], auto_df[group]
            assert values.isna().equals(auto_values.isna())
            # the name is only longer or shorter
            assert all(
                f"{value}|".startswith(f"{auto_value}|") or f"{auto_value}|".startswith(f"{value}|")
                for value, auto_value in zip(values.dropna(), auto_values.dropna())
            )
            assert set(values.dropna()) <= set(possible_names[group])

        assert not result_df["leisure"].equals(auto_df["leisure"])
        # types missing in the dictionary keep the names from the filter
        assert result_df["traffic"].equals(auto_df["traffic"]) == isinstance(hierarchy_depth, dict)

    assert len(paths) == len(depths) + 1

    # only selected roads are used, even if they have a more general name
    assert set(_load(1)[1]["traffic"].dropna()) == {
        "base|infrastructure|barrier",
        "transportation|segment|road",
    }


def test_wide_form_groups_with_depth_per_group(test_release_version: str) -> None:
    """Test if every group can have its own depth, also for the same names."""
    names: Any = {"places": {"place": ["museum", "food_and_drink"]}} | BIG_ROADS
    hierarchy_filter = {group: names for group in ("auto", "number", "all", "pairs", "missing")}
    hierarchy_depth: Any = {
        "auto": "auto",
        "number": 3,
        "all": None,
        "pairs": {("places", "place"): 3, ("base", "water"): 1},
    }

    path = convert_geometry_to_wide_form_parquet_for_hierarchy_filter(
        hierarchy_filter, GEOMETRY, release=test_release_version, hierarchy_depth=hierarchy_depth
    )
    result_df = pq.ParquetFile(path).read().to_pandas().set_index("id")
    possible_names = get_wide_form_column_names(
        hierarchy_filter, test_release_version, hierarchy_depth=hierarchy_depth
    )
    assert isinstance(possible_names, dict)

    # the same values as with a single depth for all groups
    for group, depth in (hierarchy_depth | {"missing": "auto"}).items():
        single_path = convert_geometry_to_wide_form_parquet_for_hierarchy_filter(
            {"group": names}, GEOMETRY, release=test_release_version, hierarchy_depth=depth
        )
        single_df = pq.ParquetFile(single_path).read().to_pandas().set_index("id")
        assert result_df[group].to_dict() == single_df["group"].to_dict(), group
        assert set(result_df[group].dropna()) <= set(possible_names[group])
        assert {"group": possible_names[group]} == get_wide_form_column_names(
            {"group": names}, test_release_version, hierarchy_depth=depth
        )

    assert result_df["missing"].equals(result_df["auto"])
    assert not result_df["number"].equals(result_df["auto"])
    # roads aren't in the dictionary of this group
    assert not result_df["pairs"].equals(result_df["number"])


@P.parameters("hierarchy_depth", "message")  # type: ignore
@P.case("Unknown group", {"fod": 1}, "names of groups.*'fod'")  # type: ignore
@P.case("Groups mixed with pairs", {"food": 1, ("places", "place"): 1}, "names of groups.*'place'")  # type: ignore
@P.case("Wrong pair in a group", {"food": {("places", "plac"): 1}}, "theme type pairs.*'plac'")  # type: ignore
@P.case("Wrong value in a group", {"food": "all"}, "must be a number, 'auto' or None")  # type: ignore
def test_wide_form_wrong_depth_per_group(hierarchy_depth: Any, message: str) -> None:
    """Test if wrong depths of groups raise an error."""
    with pytest.raises(ValueError, match=message):
        get_wide_form_column_names(
            {"food": {"places": {"place": "restaurant"}}},
            TEST_RELEASE_VERSION,
            hierarchy_depth=hierarchy_depth,
        )


def test_wide_form_groups_with_depth_list(test_release_version: str) -> None:
    """Test if a list is matched to the given pairs before the unused ones are skipped."""
    path = convert_geometry_to_wide_form_parquet_for_multiple_types(
        [("base", "water"), ("transportation", "segment"), ("base", "infrastructure")],
        GEOMETRY,
        release=test_release_version,
        hierarchy_depth=[0, "auto", 2],
        hierarchy_filter={
            "roads": {"transportation": {"segment": "road"}},
            "bridges": {"base": {"infrastructure": "bridge"}},
        },
    )
    result_df = pq.ParquetFile(path).read().to_pandas()
    assert set(result_df["roads"].dropna()) == {"transportation|segment|road"}
    assert "base|infrastructure|bridge|bridge" in set(result_df["bridges"])


@P.parameters("theme_type_pairs", "hierarchy_filter", "hierarchy_depth")  # type: ignore
@P.case("Whole type", [("base", "water")], None, 1)  # type: ignore
@P.case("Whole type without levels", [("places", "place")], {"places": True}, 0)  # type: ignore
@P.case(
    "Names from a single type",
    None,
    {"transportation": {"segment": ["rail", {"road": ["primary"]}]}},
    "auto",
)  # type: ignore
@P.case("Features without levels", None, {"buildings": {"building": ["residential"]}}, None)  # type: ignore
@P.case(
    "Dictionary with missing and unused pairs",
    None,
    BIG_ROADS | {"places": {"place": ["gaming_venue", "museum"]}, "base": ["water"]},
    {("places", "place"): 3, ("base", "water"): 1, ("buildings", "building"): 1},
)  # type: ignore
@P.case(
    "Cut off names",
    None,
    {
        "transportation": {"segment": {"road": {"primary": [True, {"link": False}]}}},
        "places": {"place": {"food_and_drink": False}},
    },
    {("transportation", "segment"): None, ("places", "place"): 1},
)  # type: ignore
@P.case(
    "List with a type missing in the filter",
    [("base", "water"), ("transportation", "segment")],
    BIG_ROADS,
    [1, 2],
)  # type: ignore
def test_wide_form_column_names(
    test_release_version: str, theme_type_pairs: Any, hierarchy_filter: Any, hierarchy_depth: Any
) -> None:
    """Test if the names are the same as columns in the result."""
    path = convert_geometry_to_wide_form_parquet_for_multiple_types(
        theme_type_pairs,
        GEOMETRY,
        release=test_release_version,
        hierarchy_filter=hierarchy_filter,
        hierarchy_depth=hierarchy_depth,
    )
    column_names = get_wide_form_column_names(
        hierarchy_filter,
        test_release_version,
        theme_type_pairs=theme_type_pairs,
        hierarchy_depth=hierarchy_depth,
    )
    assert column_names == pq.ParquetFile(path).schema_arrow.names[2:]


def test_wide_form_column_names_without_unused_names() -> None:
    """Test if group names which can't be used by any feature are skipped."""

    def _get_names(hierarchy_depth: Any) -> Any:
        return get_wide_form_column_names(
            {
                "gaming": {"places": {"place": "gaming_venue"}},
                "barriers": {"base": {"infrastructure": "barrier"}},
            },
            TEST_RELEASE_VERSION,
            hierarchy_depth=hierarchy_depth,
        )

    gaming, barrier = (
        "places|place|arts_and_entertainment|gaming_venue",
        "base|infrastructure|barrier",
    )
    assert _get_names("auto") == {"gaming": [gaming], "barriers": [barrier]}
    assert _get_names(1) == {
        "gaming": ["places|place|arts_and_entertainment"],
        "barriers": [barrier],
    }

    names = _get_names({("places", "place"): 3, ("base", "infrastructure"): 2})
    assert {gaming, f"{gaming}|casino"} <= set(names["gaming"])
    # every barrier has a class
    assert f"{barrier}|fence" in names["barriers"]
    assert barrier not in names["barriers"]


@P.parameters("type_filter", "cut_off_filter")  # type: ignore
@P.case("Selected parent", {"barrier": True}, {"barrier": [True, {"fence": False}]})  # type: ignore
@P.case("Whole type", True, {"barrier": {"fence": False}})  # type: ignore
def test_wide_form_column_names_with_cut_off_names(type_filter: Any, cut_off_filter: Any) -> None:
    """Test if cut off names are skipped in groups, but don't change the columns."""
    all_names, names = (
        get_wide_form_column_names(
            {"base": {"infrastructure": value}}, TEST_RELEASE_VERSION, hierarchy_depth=2
        )
        for value in (type_filter, cut_off_filter)
    )
    group_names = get_wide_form_column_names(
        {"group": {"base": {"infrastructure": cut_off_filter}}},
        TEST_RELEASE_VERSION,
        hierarchy_depth=2,
    )
    fence = "base|infrastructure|barrier|fence"

    assert names == all_names
    assert fence in names
    assert group_names == {"group": [name for name in names if name != fence]}


@P.parameters("hierarchy_depth")  # type: ignore
@P.case("Automatic", "auto")  # type: ignore
@P.case("Type", 0)  # type: ignore
@P.case("Shallower than the filter", 1)  # type: ignore
@P.case("Mixed", 2)  # type: ignore
@P.case("All levels", None)  # type: ignore
def test_group_names_are_the_same_as_columns(hierarchy_depth: Any) -> None:
    """Test if depth has the same meaning with and without groups."""
    hierarchy_filter: Any = BIG_ROADS | {
        "places": {"place": ["restaurant", "bar"]},
        "buildings": {"building": "residential"},
    }
    column_names, group_names = (
        get_wide_form_column_names(names, TEST_RELEASE_VERSION, hierarchy_depth=hierarchy_depth)
        for names in (hierarchy_filter, {"group": hierarchy_filter})
    )
    assert group_names == {"group": column_names}


def test_all_column_names_without_filter() -> None:
    """Test if both functions return the same names of all types."""
    assert get_wide_form_column_names(
        release=TEST_RELEASE_VERSION
    ) == get_all_possible_column_names(TEST_RELEASE_VERSION)
    # an empty list doesn't select all types
    assert get_wide_form_column_names(release=TEST_RELEASE_VERSION, theme_type_pairs=[]) == []


@P.parameters("hierarchy_filter")  # type: ignore
@P.case("Columns", BIG_ROADS)  # type: ignore
@P.case("Groups", {"roads": BIG_ROADS})  # type: ignore
def test_wide_form_wrong_depth_dictionary(hierarchy_filter: Any) -> None:
    """Test if a pair missing in the release raises an error."""
    kwargs: dict[str, Any] = {"hierarchy_depth": {("transportation", "road"): 1}}
    with pytest.raises(ValueError, match=r"Keys of hierarchy depth.*'road'"):
        convert_geometry_to_wide_form_parquet_for_hierarchy_filter(
            hierarchy_filter, GEOMETRY, release=TEST_RELEASE_VERSION, **kwargs
        )
    with pytest.raises(ValueError, match=r"Keys of hierarchy depth.*'road'"):
        get_wide_form_column_names(hierarchy_filter, TEST_RELEASE_VERSION, **kwargs)
