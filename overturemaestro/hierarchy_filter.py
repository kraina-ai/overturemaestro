"""
Hierarchy filter.

Dictionary based filter selecting Overture Maps features by names from the data hierarchy:
theme, type, subtype, class and subclass, or places categories. Names are validated against
the hierarchy index of a given release.
"""

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from functools import cache, reduce
from itertools import chain
from operator import and_, or_
from typing import Any, Literal, NamedTuple, Optional, Union, cast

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
    Sequence[Union[Literal[True], str, Mapping[str, "HierarchyFilterValue"]]],
    Mapping[str, "HierarchyFilterValue"],
]
"""
Selection of names below a single level of the hierarchy.

`True` selects everything, a string or a list selects children by name and a dictionary selects
children and narrows down the selection below them. `False` in a dictionary cuts off a child with
everything below it. It only removes features, without selecting anything or changing the wide form
columns. If nothing is selected inside a type, the whole type without the cut off names is used.
`True` in a list selects everything on a given level, so `[True, {"link": False}]` is everything
except links. Levels can't be skipped, except for the places categories, which have unique names and
are passed without nesting.
"""

HierarchyFilter = Mapping[str, HierarchyFilterValue]
"""
Hierarchy filter starting from the theme level.

Example: `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`.

Example with everything except primary roads:
`{"transportation": {"segment": {"road": {"primary": False}}}}`.
"""

GroupedHierarchyFilter = Mapping[str, HierarchyFilter]
"""
Named groups of hierarchy filters.

Example: `{"food": {"places": {"place": ["food_and_drink"]}}}`.
"""

HierarchyPath = tuple[str, ...]
"""
Consecutive names below the type.

Empty path means the whole type.
"""


class HierarchySelection(NamedTuple):
    """
    Selected branches of a single type hierarchy and branches with features removed from them.

    Without any paths, the whole type is used, but nothing is selected explicitly, so the wide form
    has the same columns as without a filter.
    """

    paths: tuple[HierarchyPath, ...] = ()
    excluded_paths: tuple[HierarchyPath, ...] = ()

    @property
    def is_whole_type(self) -> bool:
        """Whether the selection isn't narrowed down to any names, ignoring the cut off ones."""
        return not self.paths or () in self.paths


ResolvedHierarchyFilter = dict[tuple[str, str], HierarchySelection]
"""Selection per theme type pair."""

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
    theme_type_pairs_scope: Optional[Sequence[tuple[str, str]]] = None,
) -> dict[tuple[str, str], list[HierarchySelection]]:
    """
    Validate the filter against the release hierarchy and find selections per type.

    Features have to match any of the selections. Groups are merged into a single selection, unless
    they have different branches cut off. Theme type pairs can be limited with a scope, otherwise
    all pairs available in the release are used.
    """
    merged_paths: dict[
        tuple[str, str], dict[tuple[HierarchyPath, ...], list[tuple[HierarchyPath, ...]]]
    ] = {}
    for single_filter in _get_single_filters(hierarchy_filter, release):
        resolved_filter = resolve_single_hierarchy_filter(
            single_filter, release=release, theme_type_pairs_scope=theme_type_pairs_scope
        )
        for theme_type_pair, (paths, excluded_paths) in resolved_filter.items():
            pair_paths = merged_paths.setdefault(theme_type_pair, {})
            pair_paths.setdefault(excluded_paths, []).append(paths)

    return {
        theme_type_pair: [
            HierarchySelection(
                # no paths in any of the groups mean the whole type
                _collapse_paths(chain.from_iterable(grouped_paths)) if all(grouped_paths) else (),
                excluded_paths,
            )
            for excluded_paths, grouped_paths in pair_paths.items()
        ]
        for theme_type_pair, pair_paths in merged_paths.items()
    }


def resolve_single_hierarchy_filter(
    hierarchy_filter: HierarchyFilter,
    release: str,
    theme_type_pairs_scope: Optional[Sequence[tuple[str, str]]] = None,
) -> ResolvedHierarchyFilter:
    """
    Validate the filter without groups and find a selection per type.

    Paths under another selected path are removed, so `["food_and_drink", "restaurant"]` is reduced
    to `food_and_drink`.
    """
    available_pairs = get_available_theme_type_pairs(release=release)
    scope = list(theme_type_pairs_scope if theme_type_pairs_scope is not None else available_pairs)

    selected: dict[tuple[str, str], list[HierarchyPath]] = {}
    excluded: dict[tuple[str, str], list[HierarchyPath]] = {}
    # cut off names go first, since others are checked against them
    for path, is_selected in sorted(
        _iter_filter_paths(hierarchy_filter, ()), key=lambda item: item[1] is not False
    ):
        if is_selected is None and all(
            () in excluded.get(theme_type_pair, [])
            for theme_type_pair, _ in _resolve_path(path, release, available_pairs)
        ):
            continue
        paths_per_pair = excluded if is_selected is False else selected
        # cut off names don't select anything, so they can be outside of the scope
        path_scope = available_pairs if is_selected is False else scope
        for theme_type_pair, hierarchy_path in _resolve_path(path, release, path_scope):
            pair_paths = paths_per_pair.setdefault(theme_type_pair, [])
            if is_selected is None:
                continue
            # types selected by their theme can be still cut off
            if is_selected and len(path) > 1:
                for excluded_path in excluded.get(theme_type_pair, []):
                    if _is_under(hierarchy_path, excluded_path):
                        raise ValueError(
                            f"{'/'.join((*theme_type_pair, *hierarchy_path))} can't be selected,"
                            f" because {'/'.join((*theme_type_pair, *excluded_path))} is cut off"
                            " with False."
                        )
            pair_paths.append(hierarchy_path)

    resolved_filter = {}
    for theme_type_pair, paths in selected.items():
        excluded_paths = _collapse_paths(sorted(excluded.get(theme_type_pair, [])))
        if () not in excluded_paths:
            resolved_filter[theme_type_pair] = HierarchySelection(
                _collapse_paths(paths), excluded_paths
            )

    if not resolved_filter:
        raise ValueError("Hierarchy filter doesn't select anything.")

    return resolved_filter


def apply_hierarchy_filter(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    pyarrow_filters: Optional[Union[Sequence[Optional[Any]], Mapping[tuple[str, str], Any]]],
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]],
    release: str,
    include_alternate_categories: bool,
    theme_type_pairs_scope: Optional[Sequence[tuple[str, str]]] = None,
) -> tuple[
    list[tuple[str, str]],
    Optional[list[Optional[pc.Expression]]],
    dict[tuple[str, str], list[HierarchySelection]],
]:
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
        # without this check, cut off types would be kept whole like the ones missing in the filter
        excluded_paths = {
            path
            for single_filter in _get_single_filters(hierarchy_filter, release)
            for path, is_selected in _iter_filter_paths(single_filter, ())
            if is_selected is False
        }
        for theme_value, type_value in theme_type_pairs:
            if (theme_value, type_value) not in resolved_hierarchy_filter and (
                (theme_value,) in excluded_paths or (theme_value, type_value) in excluded_paths
            ):
                raise ValueError(
                    f"{theme_value}/{type_value} is given in theme type pairs, but it's cut off"
                    " with False in the hierarchy filter."
                )
        missing_pairs = set(resolved_hierarchy_filter).difference(map(tuple, theme_type_pairs))
        if missing_pairs:
            raise ValueError(
                "Hierarchy filter selects theme type pairs missing in theme type pairs:"
                f" {', '.join(f'{th}/{ty}' for th, ty in sorted(missing_pairs))}."
            )

    combined_filters = []
    for idx, (theme_value, type_value) in enumerate(theme_type_pairs):
        user_filter = pyarrow_filters[idx] if pyarrow_filters else None
        selection_expressions = [
            hierarchy_filter_to_pyarrow_expression(
                theme=theme_value,
                type=type_value,
                selection=selection,
                release=release,
                include_alternate_categories=include_alternate_categories,
            )
            for selection in resolved_hierarchy_filter.get(
                (theme_value, type_value), [HierarchySelection()]
            )
        ]
        expressions = [
            filters_to_expression(user_filter) if user_filter is not None else None,
            # a single selection of the whole type is enough to keep all features
            None
            if any(expression is None for expression in selection_expressions)
            else reduce(or_, selection_expressions),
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
    hierarchy_path: HierarchyPath,
    excluded_paths: tuple[HierarchyPath, ...],
    depth: int,
    release: str,
) -> set[HierarchyPath]:
    """
    Get names of features from a single branch cut to a given depth, without the cut off ones.

    The branch itself is returned only if there are features without more detailed names.
    """
    # places are cut off only by the primary category, so the names can be still used by features
    # matched by the alternate ones, which aren't checked for the whole type
    if hierarchy_path and (theme, type) == ("places", "place"):
        excluded_paths = ()
    return {
        path[:depth]
        for path in _get_feature_paths(theme, type, release)
        if _is_under(path, hierarchy_path)
        and not any(_is_under(path, excluded_path) for excluded_path in excluded_paths)
    }


def _expand_hierarchy_paths(
    theme: str,
    type: str,
    selection: HierarchySelection,
    depth: int,
    release: str,
) -> tuple[HierarchyPath, ...]:
    """
    Add more detailed names, up to a given depth, before every selected path.

    Names are ordered from the deepest and the selected path is always last, so the first matching
    one is the most detailed and the same features are matched. The empty path is the whole type.
    """
    expanded_paths: list[HierarchyPath] = []
    for path in selection.paths or ((),):
        names = {path}
        if depth > len(path):
            names |= get_possible_hierarchy_paths(
                theme, type, path, selection.excluded_paths, depth, release
            )
        expanded_paths.extend(sorted(names, key=lambda name: (-len(name), name)))
    return tuple(expanded_paths)


def hierarchy_filter_to_pyarrow_expression(
    theme: str,
    type: str,
    selection: HierarchySelection,
    release: str,
    include_alternate_categories: bool,
) -> Optional[pc.Expression]:
    """Translate a selection from a single type into a pyarrow filter."""
    if selection.is_whole_type and not selection.excluded_paths:
        return None

    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)
    expressions = []

    # "is in" is used for the cut off names, since it's false for missing values, so its negation
    # keeps them, contrary to the "equal" comparison
    if PLACES_CATEGORY_COLUMN in index.columns:
        primary_category = pc.field(*PLACES_PRIMARY_CATEGORY_FIELD)
        if not selection.is_whole_type:
            categories = _get_selected_categories(theme, type, selection.paths, release)
            is_selected = primary_category.isin(categories)
            if include_alternate_categories:
                # pyarrow can't check list membership in a dataset filter, so the list is joined
                # into a string and matched as a whole (category names are snake_case, without
                # commas)
                alternates = pc.binary_join(pc.field(*PLACES_ALTERNATE_CATEGORIES_FIELD), ",")
                pattern = "(?:^|,)(?:" + "|".join(map(re.escape, categories)) + ")(?:,|$)"
                is_selected |= pc.match_substring_regex(alternates, pattern)
            expressions.append(is_selected)
        if selection.excluded_paths:
            excluded_categories = _get_selected_categories(
                theme, type, selection.excluded_paths, release
            )
            expressions.append(~primary_category.isin(excluded_categories))
        return reduce(and_, expressions)

    if not selection.is_whole_type:
        expressions.append(
            reduce(
                or_,
                (
                    reduce(
                        and_,
                        (
                            pc.field(column) == value
                            for column, value in zip(hierarchy_columns, path)
                        ),
                    )
                    for path in sorted(selection.paths)
                ),
            )
        )
    expressions.extend(
        ~reduce(
            and_,
            (pc.field(column).isin([value]) for column, value in zip(hierarchy_columns, path)),
        )
        for path in selection.excluded_paths
    )
    return reduce(and_, expressions)


def hierarchy_filter_to_sql_condition(
    theme: str,
    type: str,
    selection: HierarchySelection,
    release: str,
    include_alternate_categories: bool,
) -> str:
    """Translate a selection from a single type into a DuckDB condition."""
    if selection.is_whole_type and not selection.excluded_paths:
        return "true"

    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)

    if selection.is_whole_type:
        condition = "true"
    elif PLACES_CATEGORY_COLUMN in index.columns:
        categories = _get_selected_categories(theme, type, selection.paths, release)
        categories_list = ", ".join(f"'{sql_escape(category)}'" for category in categories)
        condition = f"taxonomy.primary IN ({categories_list})"
        if include_alternate_categories:
            condition += f" OR list_has_any(taxonomy.alternates, [{categories_list}])"
    else:
        condition = " OR ".join(
            "("
            + " AND ".join(
                f"\"{column}\" = '{sql_escape(value)}'"
                for column, value in zip(hierarchy_columns, path)
            )
            + ")"
            for path in selection.paths
        )

    if not selection.excluded_paths:
        return condition

    # places are cut off only by the primary category
    excluded_condition = hierarchy_filter_to_sql_condition(
        theme=theme,
        type=type,
        selection=HierarchySelection(selection.excluded_paths),
        release=release,
        include_alternate_categories=False,
    )
    return f"({condition}) AND NOT COALESCE({excluded_condition}, false)"


def hierarchy_filter_to_sql_value(
    theme: str,
    type: str,
    selection: HierarchySelection,
    release: str,
    include_alternate_categories: bool,
    depth: Optional[int] = None,
) -> str:
    """
    Translate a selection from a single type into the first matching path in DuckDB.

    The value has the same format as wide form columns, e.g. `transportation|segment|road`. Paths
    are checked in the order from the filter. Places are matched by the primary category first.

    Without a depth, the value ends at the name from the filter. Otherwise, it has names up to a
    given depth, but features are still matched by the names from the filter.
    """
    paths = selection.paths or ((),)
    if depth is not None:
        paths = _expand_hierarchy_paths(theme, type, selection, depth, release)

    alternates_passes = [False]
    # the whole type matches every feature by its primary category
    if (
        include_alternate_categories
        and (theme, type) == ("places", "place")
        and () not in paths
    ):
        alternates_passes.append(True)

    when_clauses = []
    if selection.excluded_paths:
        # checked only once, since repeating it for every name uses too much memory
        excluded_condition = hierarchy_filter_to_sql_condition(
            theme=theme,
            type=type,
            selection=HierarchySelection(selection.excluded_paths),
            release=release,
            include_alternate_categories=False,
        )
        when_clauses.append(f"WHEN {excluded_condition} THEN NULL")
    for alternates_pass in alternates_passes:
        for path in paths:
            condition = hierarchy_filter_to_sql_condition(
                theme=theme,
                type=type,
                selection=HierarchySelection((path,)),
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
    selection: HierarchySelection,
    release: str,
) -> pd.DataFrame:
    """Keep only wide form columns overlapping with the selected names."""
    if selection.is_whole_type:
        return wide_column_definitions

    hierarchy_columns, index = _get_hierarchy_index(theme, type, release)

    if PLACES_CATEGORY_COLUMN in index.columns:
        categories = _get_selected_categories(theme, type, selection.paths, release)
        return wide_column_definitions[
            wide_column_definitions[PLACES_CATEGORY_COLUMN].isin(categories)
        ]

    available_columns = [c for c in hierarchy_columns if c in wide_column_definitions.columns]

    def _overlaps(row: tuple[Optional[str], ...]) -> bool:
        row_path = _to_path(row)
        # cut paths to the available levels, not to the row, since rows can have empty levels
        return any(
            row_path[: len(path)] == path[: len(available_columns)] for path in selection.paths
        )

    mask = [
        _overlaps(row) for row in wide_column_definitions[available_columns].itertuples(index=False)
    ]
    return wide_column_definitions[mask]


def _get_single_filters(
    hierarchy_filter: Union[HierarchyFilter, GroupedHierarchyFilter], release: str
) -> list[HierarchyFilter]:
    if is_grouped_hierarchy_filter(hierarchy_filter, release):
        return list(cast("GroupedHierarchyFilter", hierarchy_filter).values())
    return [hierarchy_filter]


def _iter_filter_paths(
    value: HierarchyFilterValue, prefix: HierarchyPath
) -> Iterator[tuple[HierarchyPath, Optional[bool]]]:
    """
    Get paths from the filter with information whether they are selected or cut off.

    Types without any selected names, kept because of the cut off ones, are returned with None.
    """
    if isinstance(value, bool):
        yield prefix, value
        return

    children: list[tuple[str, HierarchyFilterValue]] = []
    selections: set[Optional[bool]] = set()
    is_list = isinstance(value, Sequence) and not isinstance(value, str)
    for item in value if is_list else [value]:
        if item is True:
            selections.add(True)
            yield prefix, True
        elif isinstance(item, str):
            children.append((item, True))
        elif isinstance(item, Mapping):
            children.extend(item.items())
        else:
            location = "/".join(prefix) or "root"
            raise ValueError(
                f"Unsupported hierarchy filter value {value!r} at {location}."
                " Use a boolean, a string, a dictionary"
                " or a list of strings, dictionaries and True."
            )

    for name, child_value in children:
        for path, is_selected in _iter_filter_paths(child_value, (*prefix, name)):
            selections.add(is_selected)
            yield path, is_selected

    # names below the type are only cut off from the whole type, without selecting their parents
    if selections == {False} and len(prefix) <= 2:
        yield prefix, None


def _resolve_path(
    path: tuple[str, ...], release: str, scope: list[tuple[str, str]]
) -> list[tuple[tuple[str, str], HierarchyPath]]:
    if not path:
        return [(pair, ()) for pair in scope]

    theme_value, type_value, hierarchy_path = path[0], path[1:2], path[2:]
    theme_pairs = [(th, ty) for th, ty in scope if th == theme_value]

    available_pairs = get_available_theme_type_pairs(release=release)
    # themes are already validated, so only the scope can exclude them
    if not theme_pairs:
        raise ValueError(f"{theme_value!r} theme isn't supported in the wide form.")
    if not type_value:
        return [(pair, ()) for pair in theme_pairs]

    theme_type_pair = (theme_value, type_value[0])
    if theme_type_pair not in theme_pairs:
        if theme_type_pair in available_pairs:
            raise ValueError(f"{theme_value}/{type_value[0]} isn't supported in the wide form.")
        raise ValueError(
            f"{type_value[0]!r} isn't an available type of {theme_value} in release {release}."
        )
    if not hierarchy_path:
        return [(theme_type_pair, ())]

    hierarchy_columns, index = _get_hierarchy_index(theme_value, type_value[0], release)

    if not hierarchy_columns:
        raise ValueError(
            f"{theme_value}/{type_value[0]} doesn't have a hierarchy"
            " and can only be selected whole."
        )

    if PLACES_CATEGORY_COLUMN in index.columns:
        if len(hierarchy_path) > 1:
            raise ValueError(
                f"Places categories have unique names and have to be passed without nesting"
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


def _is_under(path: HierarchyPath, parent_path: HierarchyPath) -> bool:
    return path[: len(parent_path)] == parent_path


def _collapse_paths(paths: Iterable[HierarchyPath]) -> tuple[HierarchyPath, ...]:
    unique_paths = dict.fromkeys(paths)  # keeps the order from the filter
    return tuple(
        path
        for path in unique_paths
        if not any(path[:depth] in unique_paths for depth in range(len(path)))
    )


def _get_selected_categories(
    theme: str, type: str, paths: Iterable[HierarchyPath], release: str
) -> list[str]:
    categories_per_path = _get_categories_per_path(theme, type, release)
    return sorted({category for path in paths for category in categories_per_path[path]})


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
