"""
Hierarchy filter.

Dictionary based filter selecting Overture Maps features by names from the data hierarchy:
theme, type, subtype, class and subclass, or places categories. Names are validated against
the hierarchy index of a given release.
"""

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from functools import cache, reduce
from operator import and_, or_
from typing import Any, Optional, Union

import pandas as pd
import pyarrow.compute as pc
from pyarrow.parquet import filters_to_expression
from rq_geo_toolkit.duckdb import sql_escape

from overturemaestro.hierarchy_index import (
    PLACES_CATEGORY_COLUMN,
    load_hierarchy_release_index,
)
from overturemaestro.release_index import get_available_theme_type_pairs

__all__ = [
    "GroupedHierarchyFilter",
    "HierarchyFilter",
    "HierarchyFilterValue",
]

HierarchyFilterValue = Union[
    bool,
    str,
    Sequence[Union[str, Mapping[str, "HierarchyFilterValue"]]],
    Mapping[str, "HierarchyFilterValue"],
]
"""
Selection of names below a single level of the hierarchy.

`True` selects everything, a string or a list selects children by name and a dictionary selects
children and narrows down the selection below them. Levels can't be skipped, except for the places
categories, which have unique names and are passed as a flat list.
"""

HierarchyFilter = Mapping[str, HierarchyFilterValue]
"""
Hierarchy filter starting from the theme level.

Example: `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`.
"""

GroupedHierarchyFilter = Mapping[str, HierarchyFilter]
"""
Named groups of hierarchy filters.

Example: `{"food": {"places": {"place": ["food_and_drink"]}}}`.
"""

ResolvedHierarchyFilter = dict[tuple[str, str], Optional[list[tuple[str, ...]]]]
"""
Selected hierarchy paths below the type, per theme type pair.

None selects the whole type.
"""

PLACES_PRIMARY_CATEGORY_FIELD = ("taxonomy", "primary")
PLACES_ALTERNATE_CATEGORIES_FIELD = ("taxonomy", "alternates")


def is_grouped_hierarchy_filter(
    hierarchy_filter: Union[HierarchyFilter, GroupedHierarchyFilter], release: str
) -> bool:
    """
    Check whether the filter has named groups instead of themes on the first level.

    Raises an error if the filter doesn't start from themes, directly or inside the groups.
    """
    if not isinstance(hierarchy_filter, Mapping):
        raise ValueError(
            "Hierarchy filter must be a dictionary starting from a theme,"
            f" e.g. {{'base': {{'water': True}}}}, got {hierarchy_filter!r}."
        )

    themes = _get_themes(release)
    available_themes = f"Available themes: {', '.join(sorted(themes))}."
    keys_are_themes = [key in themes for key in hierarchy_filter.keys()]

    if all(keys_are_themes):
        return False
    if any(keys_are_themes):
        raise ValueError(
            "Hierarchy filter keys must be either all themes or all group names."
            f" {available_themes}"
        )

    for group_name, group_filter in hierarchy_filter.items():
        if not isinstance(group_filter, Mapping):
            raise ValueError(
                f"{group_name!r} isn't a theme, so it's used as a group name and must be"
                f" a dictionary with a hierarchy filter, got {group_filter!r}. {available_themes}"
            )
        for key in group_filter.keys():
            if key not in themes:
                raise ValueError(
                    f"{group_name!r} isn't a theme, so it's used as a group name,"
                    f" but {key!r} inside it isn't a theme either. {available_themes}"
                )

    return True


def resolve_hierarchy_filter(
    hierarchy_filter: Union[HierarchyFilter, GroupedHierarchyFilter],
    release: str,
    theme_type_pairs_scope: Optional[Iterable[tuple[str, str]]] = None,
) -> ResolvedHierarchyFilter:
    """
    Validate the filter against the release hierarchy and find selected paths per type.

    Grouped filters are merged into a single selection. Paths under another selected path are
    removed, so `["food_and_drink", "restaurant"]` is reduced to `food_and_drink`. Theme type pairs
    can be limited with a scope, otherwise all pairs available in the release are used.
    """
    scope = list(
        theme_type_pairs_scope
        if theme_type_pairs_scope is not None
        else get_available_theme_type_pairs(release=release)
    )

    if is_grouped_hierarchy_filter(hierarchy_filter, release):
        filters = list(hierarchy_filter.values())
    else:
        filters = [hierarchy_filter]

    selected: dict[tuple[str, str], Optional[dict[tuple[str, ...], None]]] = {}
    for single_filter in filters:
        for path in _iter_filter_paths(single_filter, ()):
            for theme_type_pair, hierarchy_path in _resolve_path(path, release, scope):
                current = selected.get(theme_type_pair, {})
                if hierarchy_path is None or current is None:
                    selected[theme_type_pair] = None
                else:
                    current[hierarchy_path] = None
                    selected[theme_type_pair] = current

    if not selected:
        raise ValueError("Hierarchy filter doesn't select anything.")

    return {
        theme_type_pair: None if paths is None else _collapse_paths(paths)
        for theme_type_pair, paths in selected.items()
    }


def apply_hierarchy_filter(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    pyarrow_filters: Optional[Union[Sequence[Optional[Any]], Mapping[tuple[str, str], Any]]],
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]],
    release: str,
    include_alternate_categories: bool,
    theme_type_pairs_scope: Optional[Iterable[tuple[str, str]]] = None,
) -> tuple[list[tuple[str, str]], Optional[list[Optional[pc.Expression]]], ResolvedHierarchyFilter]:
    """
    Get theme type pairs and pyarrow filters including the hierarchy filter.

    Without theme type pairs, the pairs from the hierarchy filter are used. Otherwise, the hierarchy
    filter can only narrow down given pairs and the pairs missing in the filter are kept whole.
    Pyarrow filters from a dictionary are matched to the used pairs, others are only validated.

    Returns:
        tuple: Theme type pairs, pyarrow filters per pair and the resolved hierarchy filter.
    """
    if hierarchy_filter is None:
        if theme_type_pairs is None:
            raise ValueError("Theme type pairs are required without a hierarchy filter.")
        if isinstance(pyarrow_filters, Mapping):
            pyarrow_filters = match_to_theme_type_pairs(
                pyarrow_filters, theme_type_pairs, release, name="pyarrow filters"
            )
        return theme_type_pairs, None if pyarrow_filters is None else list(pyarrow_filters), {}

    resolved_hierarchy_filter = resolve_hierarchy_filter(
        hierarchy_filter, release=release, theme_type_pairs_scope=theme_type_pairs_scope
    )

    if isinstance(pyarrow_filters, Mapping):
        if theme_type_pairs is None:
            theme_type_pairs = list(resolved_hierarchy_filter.keys())
        pyarrow_filters = match_to_theme_type_pairs(
            pyarrow_filters, theme_type_pairs, release, name="pyarrow filters"
        )

    if theme_type_pairs is None:
        if pyarrow_filters is not None:
            raise ValueError(
                "Pyarrow filters in a list require theme type pairs, since the order has to match."
                " Use a dictionary with theme type pairs as keys instead."
            )
        theme_type_pairs = list(resolved_hierarchy_filter.keys())
    else:
        if pyarrow_filters is not None and len(pyarrow_filters) != len(theme_type_pairs):
            raise ValueError("Pyarrow filters length doesn't match length of theme type pairs.")
        missing_pairs = set(resolved_hierarchy_filter).difference(map(tuple, theme_type_pairs))
        if missing_pairs:
            raise ValueError(
                "Hierarchy filter selects theme type pairs missing in theme type pairs:"
                f" {', '.join(f'{th}/{ty}' for th, ty in sorted(missing_pairs))}."
            )

    combined_filters = []
    for idx, (theme_value, type_value) in enumerate(theme_type_pairs):
        user_filter = pyarrow_filters[idx] if pyarrow_filters else None
        expressions = [
            filters_to_expression(user_filter) if user_filter is not None else None,
            hierarchy_filter_to_pyarrow_expression(
                theme=theme_value,
                type=type_value,
                hierarchy_paths=resolved_hierarchy_filter.get((theme_value, type_value)),
                release=release,
                include_alternate_categories=include_alternate_categories,
            ),
        ]
        not_empty_expressions = [expression for expression in expressions if expression is not None]
        combined_filters.append(
            reduce(and_, not_empty_expressions) if not_empty_expressions else None
        )

    return theme_type_pairs, combined_filters, resolved_hierarchy_filter


def match_to_theme_type_pairs(
    values: Mapping[tuple[str, str], Any],
    theme_type_pairs: list[tuple[str, str]],
    release: str,
    name: str,
    default: Any = None,
) -> list[Any]:
    """Get values from a dictionary in the order of theme type pairs."""
    available_pairs = get_available_theme_type_pairs(release=release)
    wrong_keys = [key for key in values if key not in available_pairs]
    if wrong_keys:
        raise ValueError(
            f"Keys of {name} must be theme type pairs available in release"
            f" {release}, got {', '.join(map(repr, wrong_keys))}."
        )
    return [values.get((theme, type), default) for theme, type in theme_type_pairs]


def get_possible_hierarchy_paths(
    theme: str,
    type: str,
    hierarchy_path: tuple[str, ...],
    depth: int,
    release: str,
) -> set[tuple[str, ...]]:
    """
    Get names of features from a single branch cut to a given depth.

    The branch itself is returned only if there are features without more detailed names.
    """
    return {
        path[:depth]
        for path in _get_feature_paths(theme, type, release)
        if path[: len(hierarchy_path)] == hierarchy_path
    }


def _expand_hierarchy_paths(
    theme: str,
    type: str,
    hierarchy_paths: list[tuple[str, ...]],
    depth: int,
    release: str,
) -> list[tuple[str, ...]]:
    """
    Add more detailed names, up to a given depth, before every selected path.

    Names are ordered from the deepest and the selected path is always last, so the first matching
    one is the most detailed and the same features are matched. The empty path is the whole type.
    """
    expanded_paths: list[tuple[str, ...]] = []
    for hierarchy_path in hierarchy_paths:
        if depth > len(hierarchy_path):
            possible_paths = get_possible_hierarchy_paths(
                theme, type, hierarchy_path, depth, release
            )
            expanded_paths.extend(
                sorted(possible_paths - {hierarchy_path}, key=lambda path: (-len(path), path))
            )
        expanded_paths.append(hierarchy_path)
    return expanded_paths


def hierarchy_filter_to_pyarrow_expression(
    theme: str,
    type: str,
    hierarchy_paths: Optional[list[tuple[str, ...]]],
    release: str,
    include_alternate_categories: bool,
) -> Optional[pc.Expression]:
    """Translate selected hierarchy paths of a single type into a pyarrow filter."""
    if hierarchy_paths is None:
        return None

    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)

    if PLACES_CATEGORY_COLUMN in index.columns:
        categories = _get_selected_categories(theme, type, hierarchy_paths, release)
        expressions = [pc.field(*PLACES_PRIMARY_CATEGORY_FIELD).isin(categories)]
        if include_alternate_categories:
            # pyarrow can't check list membership in a dataset filter, so the list is joined
            # into a string and matched as a whole (category names are snake_case, without commas)
            alternates = pc.binary_join(pc.field(*PLACES_ALTERNATE_CATEGORIES_FIELD), ",")
            pattern = "(?:^|,)(?:" + "|".join(map(re.escape, categories)) + ")(?:,|$)"
            expressions.append(pc.match_substring_regex(alternates, pattern))
        return reduce(or_, expressions)

    return reduce(
        or_,
        (
            reduce(
                and_,
                (pc.field(column) == value for column, value in zip(hierarchy_columns, path)),
            )
            for path in sorted(hierarchy_paths)
        ),
    )


def hierarchy_filter_to_sql_condition(
    theme: str,
    type: str,
    hierarchy_paths: Optional[list[tuple[str, ...]]],
    release: str,
    include_alternate_categories: bool,
) -> str:
    """Translate selected hierarchy paths of a single type into a DuckDB condition."""
    if hierarchy_paths is None or () in hierarchy_paths:
        return "true"

    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)

    if PLACES_CATEGORY_COLUMN in index.columns:
        categories = _get_selected_categories(theme, type, hierarchy_paths, release)
        categories_list = ", ".join(f"'{sql_escape(category)}'" for category in categories)
        conditions = [f"taxonomy.primary IN ({categories_list})"]
        if include_alternate_categories:
            conditions.append(f"list_has_any(taxonomy.alternates, [{categories_list}])")
        return " OR ".join(conditions)

    return " OR ".join(
        "("
        + " AND ".join(
            f"\"{column}\" = '{sql_escape(value)}'"
            for column, value in zip(hierarchy_columns, path)
        )
        + ")"
        for path in hierarchy_paths
    )


def hierarchy_filter_to_sql_value(
    theme: str,
    type: str,
    hierarchy_paths: Optional[list[tuple[str, ...]]],
    release: str,
    include_alternate_categories: bool,
    depth: Optional[int] = None,
) -> str:
    """
    Translate selected hierarchy paths of a single type into the first matching one in DuckDB.

    The value has the same format as wide form columns, e.g. `transportation|segment|road`. Paths
    are checked in the order from the filter. Places are matched by the primary category first.

    Without a depth, the value ends at the name from the filter. Otherwise, it has names up to a
    given depth, but features are still matched by the names from the filter.
    """
    if hierarchy_paths is None:
        hierarchy_paths = [()]
    if depth is not None:
        hierarchy_paths = _expand_hierarchy_paths(theme, type, hierarchy_paths, depth, release)

    alternates_passes = [False]
    # the whole type matches every feature by its primary category
    if (
        include_alternate_categories
        and (theme, type) == ("places", "place")
        and () not in hierarchy_paths
    ):
        alternates_passes.append(True)

    when_clauses = []
    for alternates_pass in alternates_passes:
        for path in hierarchy_paths:
            condition = hierarchy_filter_to_sql_condition(
                theme=theme,
                type=type,
                hierarchy_paths=[path],
                release=release,
                include_alternate_categories=alternates_pass,
            )
            value = sql_escape("|".join((theme, type, *path[:depth])))
            when_clauses.append(f"WHEN {condition} THEN '{value}'")

    return f"CASE {' '.join(when_clauses)} END"


def filter_wide_column_definitions(
    wide_column_definitions: pd.DataFrame,
    theme: str,
    type: str,
    hierarchy_paths: Optional[list[tuple[str, ...]]],
    release: str,
) -> pd.DataFrame:
    """Keep only wide form columns overlapping with selected hierarchy paths."""
    if hierarchy_paths is None:
        return wide_column_definitions

    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)

    if PLACES_CATEGORY_COLUMN in index.columns:
        categories = _get_selected_categories(theme, type, hierarchy_paths, release)
        return wide_column_definitions[
            wide_column_definitions[PLACES_CATEGORY_COLUMN].isin(categories)
        ]

    available_columns = [c for c in hierarchy_columns if c in wide_column_definitions.columns]

    def _overlaps(row: tuple[Optional[str], ...]) -> bool:
        row_path = _to_path(row)
        # cut paths to the available levels, not to the row, since rows can have empty levels
        return any(
            row_path[: len(path)] == path[: len(available_columns)] for path in hierarchy_paths
        )

    mask = [
        _overlaps(row) for row in wide_column_definitions[available_columns].itertuples(index=False)
    ]
    return wide_column_definitions[mask]


def _iter_filter_paths(
    value: HierarchyFilterValue, prefix: tuple[str, ...]
) -> Iterator[tuple[str, ...]]:
    if value is True:
        yield prefix
    elif isinstance(value, str):
        yield (*prefix, value)
    elif isinstance(value, Mapping):
        for key, sub_value in value.items():
            yield from _iter_filter_paths(sub_value, (*prefix, key))
    elif isinstance(value, Sequence) and all(isinstance(v, (str, Mapping)) for v in value):
        for sub_value in value:
            yield from _iter_filter_paths(sub_value, prefix)
    else:
        location = "/".join(prefix) or "root"
        raise ValueError(
            f"Unsupported hierarchy filter value {value!r} at {location}."
            " Use True, a string, a list of strings or dictionaries, or a dictionary."
        )


def _resolve_path(
    path: tuple[str, ...], release: str, scope: list[tuple[str, str]]
) -> list[tuple[tuple[str, str], Optional[tuple[str, ...]]]]:
    theme_value, type_value, hierarchy_path = path[0], path[1:2], path[2:]
    theme_pairs = [(th, ty) for th, ty in scope if th == theme_value]

    available_pairs = get_available_theme_type_pairs(release=release)
    # themes are already validated, so only the scope can exclude them
    if not theme_pairs:
        raise ValueError(f"{theme_value!r} theme isn't supported in the wide form.")
    if not type_value:
        return [(pair, None) for pair in theme_pairs]

    theme_type_pair = (theme_value, type_value[0])
    if theme_type_pair not in theme_pairs:
        if theme_type_pair in available_pairs:
            raise ValueError(f"{theme_value}/{type_value[0]} isn't supported in the wide form.")
        raise ValueError(
            f"{type_value[0]!r} isn't an available type of {theme_value} in release {release}."
        )
    if not hierarchy_path:
        return [(theme_type_pair, None)]

    hierarchy_columns, index = _get_hierarchy_index(theme_value, type_value[0], release)

    if not hierarchy_columns:
        raise ValueError(
            f"{theme_value}/{type_value[0]} doesn't have a hierarchy"
            " and can only be selected whole."
        )

    if PLACES_CATEGORY_COLUMN in index.columns:
        if len(hierarchy_path) > 1:
            raise ValueError(
                f"Places categories have unique names and have to be passed as a flat list"
                f" (got {'/'.join(path)})."
            )
        category_paths = _get_category_paths(theme_value, type_value[0], release)
        if hierarchy_path[0] not in category_paths:
            raise ValueError(
                f"{hierarchy_path[0]!r} isn't a category of {theme_value}/{type_value[0]}"
                f" in release {release}."
            )
        return [(theme_type_pair, category_paths[hierarchy_path[0]])]

    available_paths = _get_hierarchy_paths(theme_value, type_value[0], release)
    for depth in range(1, len(hierarchy_path) + 1):
        if hierarchy_path[:depth] not in available_paths:
            parent = "/".join(path[: depth + 1])
            raise ValueError(
                f"{hierarchy_path[depth - 1]!r} isn't under {parent} in release {release}."
            )

    return [(theme_type_pair, hierarchy_path)]


def _collapse_paths(paths: Iterable[tuple[str, ...]]) -> list[tuple[str, ...]]:
    unique_paths = dict.fromkeys(paths)  # keeps the order from the filter
    return [
        path
        for path in unique_paths
        if not any(path[:depth] in unique_paths for depth in range(1, len(path)))
    ]


def _get_selected_categories(
    theme: str, type: str, hierarchy_paths: list[tuple[str, ...]], release: str
) -> list[str]:
    categories_per_path = _get_categories_per_path(theme, type, release)
    return sorted({category for path in hierarchy_paths for category in categories_per_path[path]})


def _to_path(row: tuple[Optional[str], ...]) -> tuple[str, ...]:
    return tuple(value for value in row if value is not None and not pd.isna(value))


@cache
def _get_themes(release: str) -> frozenset[str]:
    return frozenset(theme for theme, _ in get_available_theme_type_pairs(release=release))


@cache
def _get_hierarchy_index(theme: str, type: str, release: str) -> tuple[list[str], pd.DataFrame]:
    """Get columns with consecutive hierarchy levels and a table with all existing names."""
    index = load_hierarchy_release_index(
        theme=theme, type=type, release=release, verbosity_mode="silent"
    )
    return [c for c in index.columns if c != PLACES_CATEGORY_COLUMN], index


@cache
def _get_feature_paths(theme: str, type: str, release: str) -> frozenset[tuple[str, ...]]:
    """Get full paths of features, without the parent names which aren't used on their own."""
    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)
    return frozenset(map(_to_path, index[hierarchy_columns].itertuples(index=False)))


@cache
def _get_hierarchy_paths(theme: str, type: str, release: str) -> frozenset[tuple[str, ...]]:
    return frozenset(
        path[:depth]
        for path in _get_feature_paths(theme, type, release)
        for depth in range(1, len(path) + 1)
    )


@cache
def _get_category_paths(theme: str, type: str, release: str) -> dict[str, tuple[str, ...]]:
    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)
    return {
        category: _to_path(row)
        for category, row in zip(
            index[PLACES_CATEGORY_COLUMN], index[hierarchy_columns].itertuples(index=False)
        )
    }


@cache
def _get_categories_per_path(
    theme: str, type: str, release: str
) -> dict[tuple[str, ...], list[str]]:
    """Get categories under every path, since checking the index for each path is slow."""
    categories_per_path: dict[tuple[str, ...], list[str]] = {}
    for category, path in _get_category_paths(theme, type, release).items():
        for depth in range(1, len(path) + 1):
            categories_per_path.setdefault(path[:depth], []).append(category)
    return categories_per_path
