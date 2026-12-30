"""Functions for retrieving Overture Maps features in a wide form."""

import shutil
import tempfile
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import compress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Protocol, Union, cast, overload

import pandas as pd
import pyarrow.parquet as pq
from rq_geo_toolkit.duckdb import (
    set_up_duckdb_connection,
    sql_escape,
)
from rq_geo_toolkit.file_utils import atomic_output_path
from rq_geo_toolkit.geoparquet_compression import compress_query_with_duckdb
from rq_geo_toolkit.geoparquet_sorting import sort_geoparquet_file_by_geometry
from shapely.geometry.base import BaseGeometry

from overturemaestro._constants import (
    GEOMETRY_COLUMN,
    INDEX_COLUMN,
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    PARQUET_ROW_GROUP_SIZE,
)
from overturemaestro._exceptions import (
    HierarchyDepthOutOfBoundsWarning,
    NegativeHierarchyDepthError,
)
from overturemaestro._rich_progress import (
    VERBOSITY_MODE,
    progress_display,
    skip_step,
    step_group,
)
from overturemaestro.data_downloader import (
    PYARROW_FILTER,
    PYARROW_FILTERS,
    _generate_geometry_hash,
    _get_pyarrow_filter_cache_key,
    _get_result_files,
    download_data_for_multiple_types,
)
from overturemaestro.elapsed_time_decorator import show_total_elapsed_time_decorator
from overturemaestro.hierarchy_filter import (
    GroupedHierarchyFilter,
    HierarchyFilter,
    HierarchySelection,
    ResolvedHierarchyFilter,
    apply_hierarchy_filter,
    filter_wide_column_definitions,
    get_possible_hierarchy_paths,
    hierarchy_filter_to_sql_condition,
    hierarchy_filter_to_sql_value,
    is_grouped_hierarchy_filter,
    match_to_theme_type_pairs,
    resolve_single_hierarchy_filter,
)
from overturemaestro.hierarchy_index import PLACES_CATEGORY_COLUMN, load_hierarchy_release_index
from overturemaestro.release_index import (
    _check_release_version,
    get_newest_release_version,
)

__all__ = [
    "convert_geometry_to_wide_form_parquet_for_all_types",
    "convert_geometry_to_wide_form_parquet_for_multiple_types",
    "get_all_possible_column_names",
    "get_wide_form_column_names",
]

if TYPE_CHECKING:  # pragma: no cover
    from pandas import DataFrame
    from pyarrow.compute import Expression


HierarchyDepth = Union[int, Literal["auto"], None]
"""
Number of hierarchy columns used in the wide form.

`"auto"` follows the names selected in the hierarchy filter (or uses all columns without them) and
`None` always uses all columns.
"""

HierarchyDepthMapping = Union[
    Mapping[tuple[str, str], HierarchyDepth],
    Mapping[str, Union[HierarchyDepth, Mapping[tuple[str, str], HierarchyDepth]]],
]
"""
Hierarchy depth per theme type pair, or per named group of the hierarchy filter.

A group can have a single value or its own dictionary with theme type pairs as keys. Missing pairs
and groups use `"auto"`.

Example: `{"food": 3, "transport": {("transportation", "segment"): 2}}`.
"""

HierarchyDepths = Union[HierarchyDepth, list[HierarchyDepth], HierarchyDepthMapping]
"""
Hierarchy depth for multiple types.

A single value for all types, a list with a value per theme type pair, or a dictionary with theme
type pairs or names of groups as keys.
"""


def _get_hierarchy_columns(theme: str, type: str, release: str, **kwargs: Any) -> list[str]:
    """Get columns with consecutive hierarchy levels existing in a given release."""
    index = load_hierarchy_release_index(theme=theme, type=type, release=release, **kwargs)
    return [column for column in index.columns if column != PLACES_CATEGORY_COLUMN]


def _check_depth_for_wide_form(
    theme: str, type: str, hierarchy_columns: list[str], depth: Optional[int] = None, **kwargs: Any
) -> int:
    depth = depth if depth is not None else len(hierarchy_columns)

    if depth < 0:
        raise NegativeHierarchyDepthError("Hierarchy depth cannot be negative")
    elif depth > len(hierarchy_columns):
        warnings.warn(
            (
                f"Provided hierarchy depth is out of bounds"
                f" (valid for {theme}/{type}: 0 - {len(hierarchy_columns)})."
                f" Value will be clipped to {len(hierarchy_columns)}."
            ),
            HierarchyDepthOutOfBoundsWarning,
            stacklevel=0,
        )
        depth = len(hierarchy_columns)

    return depth


def _transform_to_wide_form(
    theme: str,
    type: str,
    release_version: str,
    parquet_file: Path,
    output_path: Path,
    compression: str,
    compression_level: int,
    row_group_size: int,
    include_all_possible_columns: bool,
    hierarchy_columns: list[str],
    working_directory: Union[str, Path],
    verbosity_mode: VERBOSITY_MODE,
    **kwargs: Any,
) -> Path:
    connection = set_up_duckdb_connection(working_directory)

    if include_all_possible_columns:
        wide_column_definitions_df = _get_wide_column_definitions(
            theme=theme,
            type=type,
            release_version=release_version,
            hierarchy_columns=hierarchy_columns,
            verbosity_mode="silent",
        )
    else:
        joined_hierarchy_columns = ",".join(hierarchy_columns)

        available_colums_sql_query = f"""
        SELECT DISTINCT
            {joined_hierarchy_columns},
            concat_ws('|', '{theme}', '{type}', {joined_hierarchy_columns}) as column_name
        FROM read_parquet(
            '{parquet_file}',
            hive_partitioning=false
        )
        ORDER BY column_name
        """

        wide_column_definitions_df = connection.sql(available_colums_sql_query).fetchdf()

    wide_column_definitions = filter_wide_column_definitions(
        wide_column_definitions_df,
        theme=theme,
        type=type,
        selection=kwargs.get("hierarchy_selection", HierarchySelection()),
        release=release_version,
    ).to_dict(orient="records")

    case_clauses = []

    for wide_column_definition in wide_column_definitions:
        column_name = wide_column_definition["column_name"] or f"{theme}|{type}"
        conditions = []
        for condition_column in hierarchy_columns:
            if wide_column_definition[condition_column] is None or pd.isna(
                wide_column_definition[condition_column]
            ):
                conditions.append(f"{condition_column} IS NULL")
            else:
                escaped_value = sql_escape(wide_column_definition[condition_column])
                conditions.append(f"{condition_column} = '{escaped_value}'")

        joined_conditions = " AND ".join(conditions)
        case_clauses.append(f'COALESCE(({joined_conditions}), False) AS "{column_name}"')

    query = f"""
    COPY (
        SELECT
            id,
            geometry,
            {", ".join(case_clauses)}
        FROM read_parquet(
            '{parquet_file}',
            hive_partitioning=false
        )
    ) TO '{output_path}' (
        FORMAT 'parquet',
        ROW_GROUP_SIZE {row_group_size},
        COMPRESSION {compression},
        COMPRESSION_LEVEL {compression_level},
        PER_THREAD_OUTPUT false
    )
    """

    connection.execute(query)
    connection.close()

    return output_path


def _transform_to_wide_form_without_hierarchy(
    theme: str,
    type: str,
    parquet_file: Path,
    output_path: Path,
    compression: str,
    compression_level: int,
    row_group_size: int,
    working_directory: Union[str, Path],
    **kwargs: Any,
) -> Path:
    connection = set_up_duckdb_connection(working_directory)

    query = f"""
    COPY (
        SELECT
            id,
            geometry,
            true as "{theme}|{type}"
        FROM read_parquet(
            '{parquet_file}',
            hive_partitioning=false
        )
    ) TO '{output_path}' (
        FORMAT 'parquet',
        ROW_GROUP_SIZE {row_group_size},
        COMPRESSION {compression},
        COMPRESSION_LEVEL {compression_level},
        PER_THREAD_OUTPUT false
    )
    """

    connection.execute(query)
    connection.close()

    return output_path


def _escape_column_name(column_name: str) -> str:
    return column_name.replace('"', '""')


def _check_group_names(group_names: Iterable[str]) -> None:
    """Check if groups can be saved as columns, whose names are case-insensitive in DuckDB."""
    used_names = {INDEX_COLUMN, GEOMETRY_COLUMN}
    for group_name in group_names:
        if not group_name or group_name.lower() in used_names:
            raise ValueError(
                f"{group_name!r} can't be used as a group name. Names can't be empty, have to be"
                f" unique regardless of the letter case and different from {INDEX_COLUMN!r}"
                f" and {GEOMETRY_COLUMN!r}."
            )
        used_names.add(group_name.lower())


def _match_hierarchy_depths(
    hierarchy_depth: HierarchyDepths, theme_type_pairs: list[tuple[str, str]], release: str
) -> list[HierarchyDepth]:
    """Get a hierarchy depth per theme type pair."""
    if isinstance(hierarchy_depth, Mapping):
        hierarchy_depths = match_to_theme_type_pairs(
            cast("Mapping[tuple[str, str], HierarchyDepth]", hierarchy_depth),
            theme_type_pairs,
            release,
            name="hierarchy depth",
            default="auto",
        )
    elif isinstance(hierarchy_depth, list):
        if len(theme_type_pairs) != len(hierarchy_depth):
            raise ValueError(
                "Hierarchy depth list length doesn't match length of theme type pairs."
            )
        hierarchy_depths = hierarchy_depth
    else:
        hierarchy_depths = [hierarchy_depth] * len(theme_type_pairs)

    for depth in hierarchy_depths:
        if isinstance(depth, str) and depth != "auto":
            raise ValueError(f"Hierarchy depth must be a number, 'auto' or None, got {depth!r}.")

    return hierarchy_depths


def _resolve_hierarchy_groups(
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]], release: str
) -> Optional[dict[str, ResolvedHierarchyFilter]]:
    """Get a resolved filter per group, or None for a filter without groups."""
    if hierarchy_filter is None or not is_grouped_hierarchy_filter(hierarchy_filter, release):
        return None

    _check_group_names(hierarchy_filter.keys())
    return {
        group_name: resolve_single_hierarchy_filter(
            cast("HierarchyFilter", group_filter),
            release=release,
            theme_type_pairs_scope=list(get_theme_type_classification(release=release)),
        )
        for group_name, group_filter in hierarchy_filter.items()
    }


def _get_group_depths(
    hierarchy_depth: Any,
    theme_type_pairs: list[tuple[str, str]],
    grouped_hierarchy_filter: dict[str, ResolvedHierarchyFilter],
    release: str,
) -> dict[tuple[str, str, str], int]:
    """Get a validated depth per group, theme and type, without the automatic ones."""
    if not isinstance(hierarchy_depth, Mapping) or not any(
        isinstance(key, str) for key in hierarchy_depth
    ):
        hierarchy_depth = dict.fromkeys(grouped_hierarchy_filter, hierarchy_depth)

    if wrong_keys := [key for key in hierarchy_depth if key not in grouped_hierarchy_filter]:
        raise ValueError(
            "Keys of hierarchy depth must be either all theme type pairs or all names of groups"
            f" from the hierarchy filter, got {', '.join(map(repr, wrong_keys))}."
        )

    group_depths = {}
    for group_name, group_filter in grouped_hierarchy_filter.items():
        depths = _match_hierarchy_depths(
            hierarchy_depth.get(group_name, "auto"), theme_type_pairs, release
        )
        for (theme, type), depth in zip(theme_type_pairs, depths):
            if depth != "auto" and (theme, type) in group_filter:
                columns = _get_hierarchy_columns(theme, type, release, verbosity_mode="silent")
                group_depths[(group_name, theme, type)] = _check_depth_for_wide_form(
                    theme, type, columns, depth
                )
    return group_depths


def _get_hierarchy_filter_columns(
    hierarchy_depths: dict[tuple[str, str], HierarchyDepth],
    resolved_hierarchy_filter: ResolvedHierarchyFilter,
) -> dict[tuple[str, str], dict[str, ResolvedHierarchyFilter]]:
    """Get a single column per selected name, for filtered types with an automatic depth."""
    return {
        pair: {
            "|".join((*pair, *path)): {pair: selection._replace(paths=(path,))}
            for path in sorted(selection.paths)
        }
        for pair, selection in resolved_hierarchy_filter.items()
        if hierarchy_depths[pair] == "auto" and selection.paths
    }


def _transform_to_hierarchy_groups(
    theme: str,
    type: str,
    release_version: str,
    parquet_file: Path,
    output_path: Path,
    compression: str,
    compression_level: int,
    row_group_size: int,
    working_directory: Union[str, Path],
    grouped_hierarchy_filter: dict[str, ResolvedHierarchyFilter],
    include_alternate_categories: bool,
    include_empty_columns: bool,
    save_matching_names: bool,
    group_depths: dict[tuple[str, str, str], int],
) -> Path:
    connection = set_up_duckdb_connection(working_directory)

    case_clauses = []
    conditions = {}
    for group_name, resolved_hierarchy_filter in grouped_hierarchy_filter.items():
        escaped_group_name = _escape_column_name(group_name)

        if save_matching_names:
            value = "NULL"
            if (theme, type) in resolved_hierarchy_filter:
                value = hierarchy_filter_to_sql_value(
                    theme=theme,
                    type=type,
                    selection=resolved_hierarchy_filter[(theme, type)],
                    release=release_version,
                    include_alternate_categories=include_alternate_categories,
                    depth=group_depths.get((group_name, theme, type)),
                )
            case_clauses.append(f'CAST({value} AS VARCHAR) AS "{escaped_group_name}"')
            continue

        condition = "false"
        if (theme, type) in resolved_hierarchy_filter:
            condition = hierarchy_filter_to_sql_condition(
                theme=theme,
                type=type,
                selection=resolved_hierarchy_filter[(theme, type)],
                release=release_version,
                include_alternate_categories=include_alternate_categories,
            )
        conditions[escaped_group_name] = f"COALESCE(({condition}), False)"

    if conditions and not include_empty_columns:
        # single query for all columns, to read the file only once
        has_any_feature = (
            connection.sql(
                f"""
                SELECT {", ".join(f"bool_or({condition})" for condition in conditions.values())}
                FROM read_parquet('{parquet_file}', hive_partitioning=false)
                """
            )
            .limit(1)
            .fetchall()[0]
        )
        conditions = {
            column: condition
            for (column, condition), is_used in zip(conditions.items(), has_any_feature)
            if is_used
        }

    case_clauses.extend(f'{condition} AS "{column}"' for column, condition in conditions.items())

    query = f"""
    COPY (
        SELECT
            id,
            geometry,
            {", ".join(case_clauses)}
        FROM read_parquet(
            '{parquet_file}',
            hive_partitioning=false
        )
    ) TO '{output_path}' (
        FORMAT 'parquet',
        ROW_GROUP_SIZE {row_group_size},
        COMPRESSION {compression},
        COMPRESSION_LEVEL {compression_level},
        PER_THREAD_OUTPUT false
    )
    """

    connection.execute(query)
    connection.close()

    return output_path


def _prepare_download_parameters_for_poi(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
    hierachy_columns: list[str],
    pyarrow_filter: Optional["Expression"] = None,
    **kwargs: Any,
) -> tuple[list[str], Optional["Expression"]]:
    # TODO: swap to dedicated function?
    import pyarrow.compute as pc

    taxonomy_not_null_filter = pc.invert(pc.field("taxonomy").is_null())
    minimal_confidence_filter = pc.field("confidence") >= pc.scalar(
        kwargs.get("places_minimal_confidence", 0.75)
    )
    if pyarrow_filter is not None:
        pyarrow_filter = pyarrow_filter & taxonomy_not_null_filter & minimal_confidence_filter
    else:
        pyarrow_filter = taxonomy_not_null_filter & minimal_confidence_filter

    return (["taxonomy"] if hierachy_columns else [], pyarrow_filter)


def _transform_poi_to_wide_form(
    theme: str,
    type: str,
    release_version: str,
    parquet_file: Path,
    output_path: Path,
    compression: str,
    compression_level: int,
    row_group_size: int,
    include_all_possible_columns: bool,
    hierarchy_columns: list[str],
    working_directory: Union[str, Path],
    verbosity_mode: VERBOSITY_MODE,
    **kwargs: Any,
) -> Path:
    connection = set_up_duckdb_connection(working_directory)

    primary_category_only = kwargs.get("places_use_primary_category_only", False)

    wide_column_definitions = filter_wide_column_definitions(
        _get_wide_column_definitions_for_poi(
            theme=theme,
            type=type,
            release_version=release_version,
            hierarchy_columns=hierarchy_columns,
            verbosity_mode="silent",
        ),
        theme=theme,
        type=type,
        selection=kwargs.get("hierarchy_selection", HierarchySelection()),
        release=release_version,
    )

    if not include_all_possible_columns:
        if primary_category_only:
            available_colums_sql_query = f"""
            SELECT DISTINCT
                taxonomy.primary as category
            FROM read_parquet(
                '{parquet_file}',
                hive_partitioning=false
            )
            """
        else:
            available_colums_sql_query = f"""
            SELECT DISTINCT
                taxonomy.primary as category
            FROM read_parquet(
                '{parquet_file}',
                hive_partitioning=false
            )
            UNION
            SELECT DISTINCT
                UNNEST(taxonomy.alternates) as category
            FROM read_parquet(
                '{parquet_file}',
                hive_partitioning=false
            )
            """

        existing_category_names = (
            connection.sql(available_colums_sql_query).fetchdf()["category"].sort_values()
        )
        wide_column_definitions = wide_column_definitions[
            wide_column_definitions["category"].isin(existing_category_names)
        ]

    case_clauses = []

    for column_name, categories_list in (
        wide_column_definitions.groupby("column_name")["category"].agg(list).to_dict().items()
    ):
        conditions = []
        for category_name in categories_list:
            escaped_value = sql_escape(category_name)
            conditions.append(f"taxonomy.primary = '{escaped_value}'")

            if not primary_category_only:
                conditions.append(f"'{escaped_value}' IN taxonomy.alternates")

        joined_conditions = " OR ".join(conditions)
        case_clauses.append(f'COALESCE(({joined_conditions}), False) AS "{column_name}"')

    query = f"""
    COPY (
        SELECT
            id,
            geometry,
            {", ".join(case_clauses)}
        FROM read_parquet(
            '{parquet_file}',
            hive_partitioning=false
        )
    ) TO '{output_path}' (
        FORMAT 'parquet',
        ROW_GROUP_SIZE {row_group_size},
        COMPRESSION {compression},
        COMPRESSION_LEVEL {compression_level},
        PER_THREAD_OUTPUT false
    )
    """

    connection.execute(query)
    connection.close()

    return output_path


def _get_wide_column_definitions(
    theme: str,
    type: str,
    release_version: str,
    hierarchy_columns: list[str],
    verbosity_mode: VERBOSITY_MODE = "transient",
    *,
    remote_index: bool = False,
    skip_index_download: bool = False,
    **kwargs: Any,
) -> "DataFrame":
    if not hierarchy_columns:
        return pd.DataFrame(dict(column_name=[f"{theme}|{type}"]))

    all_columns_names = load_hierarchy_release_index(
        theme=theme,
        type=type,
        release=release_version,
        remote_index=remote_index,
        skip_index_download=skip_index_download,
        verbosity_mode=verbosity_mode,
    )
    columns_not_in_hierarchy = [c for c in all_columns_names.columns if c not in hierarchy_columns]
    if columns_not_in_hierarchy:
        all_columns_names = all_columns_names.drop(
            columns=columns_not_in_hierarchy
        ).drop_duplicates()
    combine_columns_fn = partial(
        _combine_columns, theme=theme, type=type, hierarchy_columns=hierarchy_columns
    )
    all_columns_names["column_name"] = all_columns_names.apply(combine_columns_fn, axis=1)
    return all_columns_names.sort_values(by="column_name")


def _combine_columns(row: pd.Series, theme: str, type: str, hierarchy_columns: list[str]) -> str:
    result = f"{theme}|{type}"
    for column_name in hierarchy_columns:
        value = row[column_name]
        # missing names are read as None or NaN, depending on the pandas version
        if pd.isna(value):
            break
        result += f"|{value}"
    return result


def _get_wide_column_definitions_for_poi(
    theme: str,
    type: str,
    release_version: str,
    hierarchy_columns: list[str],
    verbosity_mode: VERBOSITY_MODE = "transient",
    *,
    remote_index: bool = False,
    skip_index_download: bool = False,
    **kwargs: Any,
) -> "DataFrame":
    if not hierarchy_columns:
        return pd.DataFrame(dict(column_name=[f"{theme}|{type}"]))

    all_columns_names = load_hierarchy_release_index(
        theme=theme,
        type=type,
        release=release_version,
        remote_index=remote_index,
        skip_index_download=skip_index_download,
        verbosity_mode=verbosity_mode,
    )
    columns_not_in_hierarchy = [
        c for c in all_columns_names.columns if c != "category" and c not in hierarchy_columns
    ]
    if columns_not_in_hierarchy:
        all_columns_names = all_columns_names.drop(
            columns=columns_not_in_hierarchy
        ).drop_duplicates()
    combine_columns_fn = partial(
        _combine_columns, theme=theme, type=type, hierarchy_columns=hierarchy_columns
    )
    all_columns_names["column_name"] = all_columns_names.apply(combine_columns_fn, axis=1)
    return all_columns_names.sort_values(by="column_name")


class DownloadParametersPreparationCallable(Protocol):  # noqa: D101
    def __call__(  # noqa: D102
        self,
        theme: str,
        type: str,
        geometry_filter: BaseGeometry,
        hierachy_columns: list[str],
        pyarrow_filter: Optional["Expression"],
        **kwargs: Any,
    ) -> tuple[list[str], Optional["Expression"]]: ...


class DepthCheckCallable(Protocol):  # noqa: D101
    def __call__(  # noqa: D102
        self,
        theme: str,
        type: str,
        hierarchy_columns: list[str],
        depth: Optional[int],
        **kwargs: Any,
    ) -> int: ...


class DataTransformationCallable(Protocol):  # noqa: D101
    def __call__(  # noqa: D102
        self,
        theme: str,
        type: str,
        release_version: str,
        parquet_file: Path,
        output_path: Path,
        compression: str,
        compression_level: int,
        row_group_size: int,
        include_all_possible_columns: bool,
        hierarchy_columns: list[str],
        working_directory: Union[str, Path],
        verbosity_mode: VERBOSITY_MODE,
        **kwargs: Any,
    ) -> Path: ...


class GetWideColumnDefinitionsCallable(Protocol):  # noqa: D101
    def __call__(  # noqa: D102
        self,
        theme: str,
        type: str,
        release_version: str,
        hierarchy_columns: list[str],
        verbosity_mode: VERBOSITY_MODE,
        **kwargs: Any,
    ) -> "DataFrame": ...


@dataclass
class WideFormDefinition:
    """Helper object for theme type wide form logic definition."""

    download_parameters_preparation_function: Optional[DownloadParametersPreparationCallable] = None
    depth_check_function: DepthCheckCallable = _check_depth_for_wide_form
    data_transform_function: DataTransformationCallable = _transform_to_wide_form
    get_wide_column_definitions_function: GetWideColumnDefinitionsCallable = (
        _get_wide_column_definitions
    )


THEME_TYPE_CLASSIFICATION: dict[tuple[str, str], WideFormDefinition] = {
    ("base", "infrastructure"): WideFormDefinition(),
    ("base", "land"): WideFormDefinition(),
    ("base", "land_cover"): WideFormDefinition(),
    ("base", "land_use"): WideFormDefinition(),
    ("base", "water"): WideFormDefinition(),
    ("transportation", "segment"): WideFormDefinition(),
    ("places", "place"): WideFormDefinition(
        download_parameters_preparation_function=_prepare_download_parameters_for_poi,
        data_transform_function=_transform_poi_to_wide_form,
        get_wide_column_definitions_function=_get_wide_column_definitions_for_poi,
    ),
    ("buildings", "building"): WideFormDefinition(),
}
"""
Types available in the wide form.

Their hierarchy columns are read from the hierarchy index.
"""


def get_theme_type_classification(release: str) -> dict[tuple[str, str], WideFormDefinition]:
    classification = THEME_TYPE_CLASSIFICATION.copy()

    if release < "2024-05-16-beta.0":
        classification.pop(("base", "land_cover"))

    return classification


@overload
def convert_geometry_to_wide_form_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path: ...


@overload
def convert_geometry_to_wide_form_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    release: str,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path: ...


@overload
def convert_geometry_to_wide_form_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path: ...


@show_total_elapsed_time_decorator(total_steps=5)  # type: ignore[untyped-decorator]
def convert_geometry_to_wide_form_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path:
    """
    Get GeoParquet file for a given geometry in a wide format for multiple types.

    Automatically downloads Overture Maps dataset for a given release and theme/type pairs
    in a concurrent manner and returns a single file as a result with multiple columns based
    on dataset schema.

    Args:
        theme_type_pairs (Optional[list[tuple[str, str]]]): Pairs of themes and types of
            the dataset. If None, taken from the hierarchy filter.
        geometry_filter (BaseGeometry): Geometry used to filter data.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        include_all_possible_columns (bool, optional): Whether to have always the same list of
            columns in the resulting file. This ensures that always the same set of columns is
            returned for a given release for different regions. This also means, that some columns
            might be all filled with a False value. Defaults to True.
        hierarchy_depth (HierarchyDepths, optional): Depth used to calculate how many hierarchy
            columns should be used to generate the wide form of the data. Can be a single value,
            a list of values, one per theme type pair, or a dictionary with theme type pairs as
            keys. Pairs missing in the dictionary use "auto" and unused ones are ignored, but they
            have to exist in the release. If "auto", will use a single column per name selected in
            the hierarchy filter, or all available columns without such names. If None, will always
            use all available columns. With named groups, sets the level of the names in the
            group columns, without changing the selected features. Names of groups can be also used
            as keys, with a single value or a dictionary with theme type pairs,
            e.g. `{"food": 3, "transport": {("transportation", "segment"): 2}}`.
            Defaults to "auto".
        pyarrow_filters (Optional[PYARROW_FILTERS], optional): Pyarrow expressions used to filter
            specific theme type pairs. Can be a list of the same length as the list of theme type
            pairs, or a dictionary with theme type pairs as keys. Pairs missing in the dictionary
            aren't filtered and unused ones are ignored, but they have to exist in the release.
            Defaults to None.
        hierarchy_filter (Optional[Union[HierarchyFilter, GroupedHierarchyFilter]], optional):
            Names from the data hierarchy starting from the theme used to select and filter features
            and wide form columns, e.g.
            `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`. `False` cuts off a
            name with everything below it. Levels can't be skipped, except for places categories,
            which are passed without nesting, as names from any taxonomy level and match all their
            descendants. If theme type pairs are None, they are taken from the filter. Otherwise,
            the filter can only narrow down given pairs. With named groups, e.g.
            `{"food": {"places": {"place": ["food_and_drink"]}}}`, the result has a single text
            column per group instead of the hierarchy columns, with the first name from the group
            matching the feature, e.g. `places|place|food_and_drink`, or null. Theme type pairs
            missing in all groups are skipped then. Defaults to None.
        compression (str, optional): Compression of the final parquet file.
            Check https://duckdb.org/docs/sql/statements/copy#parquet-options for more info.
            Remember to change compression level together with this parameter.
            Defaults to "zstd".
        compression_level (int, optional): Compression level of the final parquet file.
            Check https://duckdb.org/docs/sql/statements/copy#parquet-options for more info.
            Defaults to 3.
        row_group_size (int, optional): Approximate number of rows per row group in the final
            parquet file. Defaults to 100_000.
        result_file_path (Union[str, Path], optional): Where to save
            the geoparquet file. If not provided, will be generated based on hashes
            from filters. Defaults to None.
        ignore_cache (bool, optional): Whether to ignore precalculated geoparquet files or not.
            Defaults to False.
        working_directory (Union[str, Path], optional): Directory where to save
            the downloaded `*.parquet` files. Defaults to "files".
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".
        max_workers (Optional[int], optional): Max number of multiprocessing workers used to
            process the dataset. Defaults to None.
        sort_result (bool, optional): Whether to sort the result by geometry or not.
            Defaults to True.
        places_use_primary_category_only (bool, optional): Whether to use only primary category
            from the places dataset. Defaults to False.
        places_minimal_confidence (float, optional): Minimal confidence level for the places
            dataset. Defaults to 0.75.

    Returns:
        Path: Path to the generated GeoParquet file.
    """
    if not release:
        release = get_newest_release_version()

    classified_theme_type_pairs = list(get_theme_type_classification(release=release).keys())

    grouped_hierarchy_filter = _resolve_hierarchy_groups(hierarchy_filter, release)

    theme_type_pairs, pyarrow_filters, merged_hierarchy_filter = apply_hierarchy_filter(
        theme_type_pairs=theme_type_pairs,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        release=release,
        include_alternate_categories=not places_use_primary_category_only,
        theme_type_pairs_scope=classified_theme_type_pairs,
    )

    if pyarrow_filters is not None and len(theme_type_pairs) != len(pyarrow_filters):
        raise ValueError("Pyarrow filters length doesn't match length of theme type pairs.")

    group_depths: dict[tuple[str, str, str], int] = {}
    if grouped_hierarchy_filter is not None:
        group_depths = _get_group_depths(
            hierarchy_depth, theme_type_pairs, grouped_hierarchy_filter, release
        )
        # depth of groups is applied only to the names, matching requires all hierarchy columns
        hierarchy_depth = "auto"

        # features from types without any group would have only empty values
        is_pair_used = [
            (theme_value, type_value) in merged_hierarchy_filter
            for theme_value, type_value in theme_type_pairs
        ]
        theme_type_pairs = list(compress(theme_type_pairs, is_pair_used))
        if pyarrow_filters is not None:
            pyarrow_filters = list(compress(pyarrow_filters, is_pair_used))

    hierarchy_depths = _match_hierarchy_depths(hierarchy_depth, theme_type_pairs, release)

    # there is always a single selection per type without groups
    resolved_hierarchy_filter: ResolvedHierarchyFilter = (
        {pair: selection for pair, (selection,) in merged_hierarchy_filter.items()}
        if grouped_hierarchy_filter is None
        else {}
    )
    # columns ending at the names from the filter, for types with an automatic depth
    filter_columns = _get_hierarchy_filter_columns(
        {
            (theme_value, type_value): depth
            for (theme_value, type_value), depth in zip(theme_type_pairs, hierarchy_depths)
        },
        resolved_hierarchy_filter,
    )
    # other types have columns limited to the subtrees from the filter
    filter_subtrees = {
        pair: selection
        for pair, selection in resolved_hierarchy_filter.items()
        if pair not in filter_columns and not selection.is_whole_type
    }
    # "auto" is already applied, so it means all available columns from now on
    numeric_hierarchy_depths = [None if depth == "auto" else depth for depth in hierarchy_depths]
    numeric_hierarchy_depth = (
        numeric_hierarchy_depths
        if isinstance(hierarchy_depth, (list, Mapping))
        else None
        if hierarchy_depth == "auto"
        else hierarchy_depth
    )

    pyarrow_filters_list = []
    for idx in range(len(theme_type_pairs)):
        _pyarrow_filter = pyarrow_filters[idx] if pyarrow_filters else None

        if _pyarrow_filter is not None:
            from pyarrow.parquet import filters_to_expression

            _pyarrow_filter = filters_to_expression(_pyarrow_filter)

        pyarrow_filters_list.append(_pyarrow_filter)

    if result_file_path is None:
        result_file_path = working_directory / _generate_result_file_path(
            release=release,
            theme_type_pairs=theme_type_pairs,
            geometry_filter=geometry_filter,
            include_all_possible_columns=include_all_possible_columns,
            hierarchy_depth=numeric_hierarchy_depth,
            pyarrow_filters=pyarrow_filters_list,
            sort_result=sort_result,
            places_use_primary_category_only=places_use_primary_category_only,
            places_minimal_confidence=places_minimal_confidence,
            # added only when used, so the paths of other results don't change
            **(
                {"hierarchy_filter_group_names": sorted(grouped_hierarchy_filter.items())}
                if grouped_hierarchy_filter is not None
                else {}
            ),
            **(
                {"hierarchy_filter_group_depths": sorted(group_depths.items())}
                if group_depths
                else {}
            ),
            **(
                {"hierarchy_filter_columns": sorted(filter_columns.items())}
                if filter_columns
                else {}
            ),
            **(
                {"hierarchy_filter_subtrees": sorted(filter_subtrees.items())}
                if filter_subtrees
                else {}
            ),
        )

    result_file_path = Path(result_file_path)

    if not result_file_path.exists() or ignore_cache:
        result_file_path.parent.mkdir(exist_ok=True, parents=True)

        prepared_download_parameters = _prepare_download_parameters_for_all_theme_type_pairs(
            release=release,
            theme_type_pairs=theme_type_pairs,
            geometry_filter=geometry_filter,
            hierarchy_depth=numeric_hierarchy_depth,
            pyarrow_filters=pyarrow_filters_list,
            verbosity_mode=verbosity_mode,
            places_minimal_confidence=places_minimal_confidence,
        )

        hierachy_columns_list, columns_to_download_list, pyarrow_filter_list = zip(
            *prepared_download_parameters
        )

        columns_to_download_per_type: list[Optional[list[str]]] = [
            [INDEX_COLUMN, GEOMETRY_COLUMN, *columns_to_download]
            for columns_to_download in columns_to_download_list
        ]
        downloaded_parquet_files = [
            downloaded_file_path
            for downloaded_file_path, _ in _get_result_files(
                release=release,
                theme_type_pairs=theme_type_pairs,
                geometry_filter=geometry_filter,
                pyarrow_filters=pyarrow_filter_list,
                columns_to_download=columns_to_download_per_type,
                working_directory=Path(working_directory),
                sort_result=False,
            )
        ]
        # a group has to be started before the download, so check for cached files first
        if ignore_cache or not all(path.exists() for path in downloaded_parquet_files):
            step_group("Downloading data")
            downloaded_parquet_files = download_data_for_multiple_types(
                release=release,
                theme_type_pairs=theme_type_pairs,
                geometry_filter=geometry_filter,
                pyarrow_filters=pyarrow_filter_list,
                columns_to_download=columns_to_download_per_type,
                compression=compression,
                compression_level=compression_level,
                row_group_size=row_group_size,
                ignore_cache=ignore_cache,
                working_directory=working_directory,
                verbosity_mode=verbosity_mode,
                max_workers=max_workers,
                sort_result=False,
            )
        else:
            skip_step("Downloading data")

        with tempfile.TemporaryDirectory(dir=Path(working_directory).resolve()) as tmp_dir_name:
            tmp_dir_path = Path(tmp_dir_name)

            merged_parquet_path = (
                tmp_dir_path / f"{result_file_path.stem}_merged{result_file_path.suffix}"
            )

            transformed_wide_form_directory_output = tmp_dir_path / "wide_form_files"
            transformed_wide_form_directory_output.mkdir(parents=True, exist_ok=True)

            with (
                progress_display(verbosity_mode) as display,
                display.bar("Transforming data into wide form", step="major") as task,
            ):
                for (
                    (theme_value, type_value),
                    hierachy_columns,
                    downloaded_parquet_file,
                ) in task.track(
                    zip(theme_type_pairs, hierachy_columns_list, downloaded_parquet_files),
                    len(theme_type_pairs),
                ):
                    wide_form_definition = get_theme_type_classification(release=release)[
                        (theme_value, type_value)
                    ]

                    output_path = (
                        transformed_wide_form_directory_output
                        / f"{theme_value}_{type_value}.parquet"
                    )
                    if len(theme_type_pairs) == 1:
                        output_path = merged_parquet_path

                    column_groups = (
                        grouped_hierarchy_filter
                        if grouped_hierarchy_filter is not None
                        else filter_columns.get((theme_value, type_value))
                    )

                    if column_groups is not None:
                        _transform_to_hierarchy_groups(
                            theme=theme_value,
                            type=type_value,
                            release_version=release,
                            parquet_file=downloaded_parquet_file,
                            output_path=output_path,
                            compression=compression,
                            compression_level=compression_level,
                            row_group_size=row_group_size,
                            working_directory=tmp_dir_path,
                            grouped_hierarchy_filter=column_groups,
                            include_alternate_categories=not places_use_primary_category_only,
                            include_empty_columns=(
                                grouped_hierarchy_filter is not None or include_all_possible_columns
                            ),
                            save_matching_names=grouped_hierarchy_filter is not None,
                            group_depths=group_depths,
                        )
                    elif not hierachy_columns:
                        _transform_to_wide_form_without_hierarchy(
                            theme=theme_value,
                            type=type_value,
                            parquet_file=downloaded_parquet_file,
                            output_path=output_path,
                            compression=compression,
                            compression_level=compression_level,
                            row_group_size=row_group_size,
                            working_directory=tmp_dir_path,
                        )
                    else:
                        wide_form_definition.data_transform_function(
                            theme=theme_value,
                            type=type_value,
                            release_version=release,
                            parquet_file=downloaded_parquet_file,
                            output_path=output_path,
                            compression=compression,
                            compression_level=compression_level,
                            row_group_size=row_group_size,
                            include_all_possible_columns=include_all_possible_columns,
                            hierarchy_columns=hierachy_columns,
                            working_directory=tmp_dir_path,
                            verbosity_mode=verbosity_mode,
                            places_use_primary_category_only=places_use_primary_category_only,
                            hierarchy_selection=resolved_hierarchy_filter.get(
                                (theme_value, type_value), HierarchySelection()
                            ),
                        )

            if len(theme_type_pairs) > 1:
                with (
                    progress_display(verbosity_mode) as display,
                    display.spinner("Joining results to a single file", step="major"),
                ):
                    _combine_multiple_wide_form_files(
                        theme_type_pairs=theme_type_pairs,
                        transformed_wide_form_directory=transformed_wide_form_directory_output,
                        output_path=merged_parquet_path,
                        compression=compression,
                        compression_level=compression_level,
                        row_group_size=row_group_size,
                        working_directory=tmp_dir_path,
                        fill_missing_with_false=grouped_hierarchy_filter is None,
                    )
            else:
                skip_step("Joining results to a single file")

            if sort_result:
                total_rows = pq.read_metadata(merged_parquet_path).num_rows
                with (
                    progress_display(verbosity_mode) as display,
                    display.bar("Sorting result file by geometry", total_rows, step="major") as bar,
                ):
                    columns = pq.read_schema(merged_parquet_path).names
                    # only boolean columns can be packed, group columns with text are kept as is
                    value_columns = (
                        [col for col in columns if col not in (INDEX_COLUMN, GEOMETRY_COLUMN)]
                        if grouped_hierarchy_filter is None
                        else None
                    )

                    compressed_parquet_path = tmp_dir_path / "_compressed.parquet"
                    _compress_value_columns(
                        input_file=merged_parquet_path,
                        output_file=compressed_parquet_path,
                        value_columns=value_columns,
                        working_directory=tmp_dir_path,
                    )

                    merged_parquet_path.unlink(missing_ok=True)

                    sorted_parquet_path = tmp_dir_path / "_sorted.parquet"
                    sort_geoparquet_file_by_geometry(
                        input_file_path=compressed_parquet_path,
                        output_file_path=sorted_parquet_path,
                        compression="zstd",
                        compression_level=3,
                        row_group_size=row_group_size,
                        working_directory=working_directory,
                        sort_extent=geometry_filter.bounds,
                        verbosity_mode=verbosity_mode,
                        progress_callback=bar.update,
                    )

                    compressed_parquet_path.unlink(missing_ok=True)

                    _decompress_value_columns(
                        input_file=sorted_parquet_path,
                        output_file=result_file_path,
                        value_columns=value_columns,
                        working_directory=tmp_dir_path,
                        compression=compression,
                        compression_level=compression_level,
                        row_group_size=row_group_size,
                        verbosity_mode=verbosity_mode,
                    )

                    bar.update(total_rows)

                    sorted_parquet_path.unlink(missing_ok=True)
            else:
                skip_step("Sorting result file by geometry")
                # moved through a temporary file, because the result can be on another filesystem
                with atomic_output_path(result_file_path) as tmp_result_file_path:
                    shutil.move(merged_parquet_path, tmp_result_file_path)

    return result_file_path


@overload
def convert_geometry_to_wide_form_parquet_for_all_types(
    geometry_filter: BaseGeometry,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path: ...


@overload
def convert_geometry_to_wide_form_parquet_for_all_types(
    geometry_filter: BaseGeometry,
    release: str,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path: ...


@overload
def convert_geometry_to_wide_form_parquet_for_all_types(
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path: ...


def convert_geometry_to_wide_form_parquet_for_all_types(
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    include_all_possible_columns: bool = True,
    hierarchy_depth: HierarchyDepths = "auto",
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
    places_use_primary_category_only: bool = False,
    places_minimal_confidence: float = 0.75,
) -> Path:
    """
    Get GeoParquet file for a given geometry in a wide format for all types.

    Automatically downloads Overture Maps dataset for a given release and all available theme/types
    in a concurrent manner and returns a single file as a result with multiple columns based
    on dataset schema.

    Args:
        geometry_filter (BaseGeometry): Geometry used to filter data.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        include_all_possible_columns (bool, optional): Whether to have always the same list of
            columns in the resulting file. This ensures that always the same set of columns is
            returned for a given release for different regions. This also means, that some columns
            might be all filled with a False value. Defaults to True.
        hierarchy_depth (HierarchyDepths, optional): Depth used to calculate how many hierarchy
            columns should be used to generate the wide form of the data. Can be a single value,
            a list of values, one per theme type pair, or a dictionary with theme type pairs as
            keys. Pairs missing in the dictionary use "auto" and unused ones are ignored, but they
            have to exist in the release. If "auto", will use a single column per name selected in
            the hierarchy filter, or all available columns without such names. If None, will always
            use all available columns. With named groups, sets the level of the names in the
            group columns, without changing the selected features. Names of groups can be also used
            as keys, with a single value or a dictionary with theme type pairs,
            e.g. `{"food": 3, "transport": {("transportation", "segment"): 2}}`.
            Defaults to "auto".
        pyarrow_filters (Optional[PYARROW_FILTERS], optional): Pyarrow expressions used to filter
            specific theme type pairs. Can be a list of the same length as the list of theme type
            pairs, or a dictionary with theme type pairs as keys. Pairs missing in the dictionary
            aren't filtered and unused ones are ignored, but they have to exist in the release.
            Defaults to None.
        hierarchy_filter (Optional[Union[HierarchyFilter, GroupedHierarchyFilter]], optional):
            Names from the data hierarchy starting from the theme used to select and filter features
            and wide form columns, e.g.
            `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`. If provided, only
            the types from the filter are downloaded. `False` cuts off a name with everything below
            it. Levels can't be skipped, except for places categories, which are passed without
            nesting, as names from any taxonomy level and match all their descendants. With named
            groups, e.g. `{"food": {"places": {"place": ["food_and_drink"]}}}`, the result has a
            single text column per group instead of the hierarchy columns, with the first name from
            the group matching the feature, e.g. `places|place|food_and_drink`, or null. Defaults to
            None.
        compression (str, optional): Compression of the final parquet file.
            Check https://duckdb.org/docs/sql/statements/copy#parquet-options for more info.
            Remember to change compression level together with this parameter.
            Defaults to "zstd".
        compression_level (int, optional): Compression level of the final parquet file.
            Check https://duckdb.org/docs/sql/statements/copy#parquet-options for more info.
            Defaults to 3.
        row_group_size (int, optional): Approximate number of rows per row group in the final
            parquet file. Defaults to 100_000.
        result_file_path (Union[str, Path], optional): Where to save
            the geoparquet file. If not provided, will be generated based on hashes
            from filters. Defaults to None.
        ignore_cache (bool, optional): Whether to ignore precalculated geoparquet files or not.
            Defaults to False.
        working_directory (Union[str, Path], optional): Directory where to save
            the downloaded `*.parquet` files. Defaults to "files".
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".
        max_workers (Optional[int], optional): Max number of multiprocessing workers used to
            process the dataset. Defaults to None.
        sort_result (bool, optional): Whether to sort the result by geometry or not.
            Defaults to True.
        places_use_primary_category_only (bool, optional): Whether to use only primary category
            from the places dataset. Defaults to False.
        places_minimal_confidence (float, optional): Minimal confidence level for the places
            dataset. Defaults to 0.75.

    Returns:
        Path: Path to the generated GeoParquet file.
    """
    if not release:
        release = get_newest_release_version()

    return convert_geometry_to_wide_form_parquet_for_multiple_types(
        theme_type_pairs=(
            None
            if hierarchy_filter is not None
            else list(get_theme_type_classification(release=release).keys())
        ),
        geometry_filter=geometry_filter,
        release=release,
        include_all_possible_columns=include_all_possible_columns,
        hierarchy_depth=hierarchy_depth,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        result_file_path=result_file_path,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
        places_use_primary_category_only=places_use_primary_category_only,
        places_minimal_confidence=places_minimal_confidence,
    )


def get_all_possible_column_names(
    release: Optional[str] = None,
    theme: Optional[str] = None,
    type: Optional[str] = None,
    hierarchy_depth: Optional[int] = None,
    *,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> list[str]:
    """
    Get a list of all possible columns.

    Args:
        release (Optional[str], optional): Select the release for which the list should be returned.
            If None, will return for the newest release. Defaults to None.
        theme (Optional[str], optional): Select the theme of the dataset. If None, will return
            the list for all datasets. Defaults to None.
        type (Optional[str], optional): Select the type of the dataset. If None, will return
            the list for all datasets. Defaults to None.
        hierarchy_depth (Optional[int]): Depth used to calculate how many hierarchy columns should
            be used to generate the wide form of the data. If None, will use all available columns.
            Defaults to None.
        remote_index (bool, optional): Avoid downloading the index and stream it from remote source.
            Defaults to False.
        skip_index_download (bool, optional): Avoid downloading the index if doesn't exist locally
            and generate it instead. Defaults to False.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        list[str]: List of column names.
    """
    if (theme is None and type is not None) or (theme is not None and type is None):
        raise ValueError("Theme and type both have to be present or None.")

    if not release:
        release = get_newest_release_version()

    _check_release_version(release)

    if theme and type:
        definitions = {(theme, type): get_theme_type_classification(release=release)[(theme, type)]}
    else:
        definitions = get_theme_type_classification(release=release)

    columns = []
    for theme_value, type_value in definitions:
        columns.extend(
            _get_type_column_names(
                theme=theme_value,
                type=type_value,
                release=release,
                hierarchy_depth=hierarchy_depth,
                selection=HierarchySelection(),
                remote_index=remote_index,
                skip_index_download=skip_index_download,
                verbosity_mode=verbosity_mode,
            )
        )

    return sorted(columns)


def get_wide_form_column_names(
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    release: Optional[str] = None,
    *,
    theme_type_pairs: Optional[list[tuple[str, str]]] = None,
    hierarchy_depth: HierarchyDepths = "auto",
) -> Union[list[str], dict[str, list[str]]]:
    """
    Get columns, or values of the group columns, returned by the wide form for given parameters.

    Only the index with names from the release is used, without downloading any features.

    Args:
        hierarchy_filter (Optional[Union[HierarchyFilter, GroupedHierarchyFilter]], optional):
            Names from the data hierarchy, the same as in the wide form functions.
            Defaults to None.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        theme_type_pairs (Optional[list[tuple[str, str]]], optional): Pairs of themes and types of
            the dataset. If None, taken from the hierarchy filter, or all types available in
            the wide form are used without the filter. Defaults to None.
        hierarchy_depth (HierarchyDepths, optional): Depth of the names, the same as in the wide
            form functions: a single value, a list with a value per theme type pair, or
            a dictionary with theme type pairs or names of groups as keys. Defaults to "auto".

    Returns:
        Union[list[str], dict[str, list[str]]]: Without named groups, a list of columns returned
            with `include_all_possible_columns=True`, in the same order. With named groups,
            a dictionary with sorted possible values of every group column. If the depth isn't
            "auto", names which can't be used by any feature are skipped.
    """
    if not release:
        release = get_newest_release_version()

    _check_release_version(release)

    classified_theme_type_pairs = list(get_theme_type_classification(release=release))
    if hierarchy_filter is None and theme_type_pairs is None:  # noqa: FURB124
        theme_type_pairs = classified_theme_type_pairs

    grouped_hierarchy_filter = _resolve_hierarchy_groups(hierarchy_filter, release)
    theme_type_pairs, _, merged_hierarchy_filter = apply_hierarchy_filter(
        theme_type_pairs=theme_type_pairs,
        pyarrow_filters=None,
        hierarchy_filter=hierarchy_filter,
        release=release,
        include_alternate_categories=False,
        theme_type_pairs_scope=classified_theme_type_pairs,
    )
    if grouped_hierarchy_filter is not None:
        group_depths = _get_group_depths(
            hierarchy_depth, theme_type_pairs, grouped_hierarchy_filter, release
        )
        group_values = {}
        for group_name, group_filter in grouped_hierarchy_filter.items():
            values: set[str] = set()
            for pair, selection in group_filter.items():
                group_depth = group_depths.get((group_name, *pair))
                for path in selection.paths or ((),):
                    names = (
                        {path}
                        if group_depth is None
                        else get_possible_hierarchy_paths(
                            *pair, path, selection.excluded_paths, group_depth, release
                        )
                    )
                    values.update("|".join((*pair, *name)) for name in names)
            group_values[group_name] = sorted(values)
        return group_values

    depths = _match_hierarchy_depths(hierarchy_depth, theme_type_pairs, release)
    hierarchy_depths = dict(zip(theme_type_pairs, depths))
    # there is always a single selection per type without groups
    resolved_hierarchy_filter = {
        pair: selection for pair, (selection,) in merged_hierarchy_filter.items()
    }

    filter_columns = _get_hierarchy_filter_columns(hierarchy_depths, resolved_hierarchy_filter)
    columns: list[str] = []
    for (theme, type), depth in hierarchy_depths.items():
        if (theme, type) in filter_columns:
            columns.extend(filter_columns[(theme, type)])
        else:
            columns.extend(
                _get_type_column_names(
                    theme=theme,
                    type=type,
                    release=release,
                    hierarchy_depth=None if depth == "auto" else depth,
                    selection=resolved_hierarchy_filter.get((theme, type), HierarchySelection()),
                    verbosity_mode="silent",
                )
            )

    # columns are sorted only when multiple types are joined
    return columns if len(hierarchy_depths) == 1 else sorted(columns)


def _get_type_column_names(
    theme: str,
    type: str,
    release: str,
    hierarchy_depth: Optional[int],
    selection: HierarchySelection,
    **kwargs: Any,
) -> list[str]:
    """Get columns of a single type, limited to the names selected in the hierarchy filter."""
    wide_form_definition = get_theme_type_classification(release=release)[(theme, type)]
    all_hierarchy_columns = _get_hierarchy_columns(
        theme=theme, type=type, release=release, **kwargs
    )
    depth = wide_form_definition.depth_check_function(
        theme=theme,
        type=type,
        hierarchy_columns=all_hierarchy_columns,
        depth=hierarchy_depth,
    )
    df = wide_form_definition.get_wide_column_definitions_function(
        theme=theme,
        type=type,
        release_version=release,
        hierarchy_columns=all_hierarchy_columns[:depth],
        **kwargs,
    )
    # without any level there is only a single column for the whole type
    if depth > 0:
        df = filter_wide_column_definitions(
            df, theme=theme, type=type, selection=selection, release=release
        )
    return list(df["column_name"].unique())


def _generate_result_file_path(
    release: str,
    theme_type_pairs: list[tuple[str, str]],
    geometry_filter: "BaseGeometry",
    include_all_possible_columns: bool,
    hierarchy_depth: Optional[Union[int, list[Optional[int]]]],
    pyarrow_filters: Optional[list[Union["Expression", None]]],
    sort_result: bool,
    **kwargs: Any,
) -> Path:
    import hashlib

    directory = Path(release)

    params_per_theme_type_pair = {
        theme_type_pair: (
            hierarchy_depth[idx] if isinstance(hierarchy_depth, list) else hierarchy_depth,
            pyarrow_filters[idx] if pyarrow_filters else None,
        )
        for idx, theme_type_pair in enumerate(theme_type_pairs)
    }

    sorted_theme_type_pairs = sorted(theme_type_pairs)

    if len(theme_type_pairs) == 1:
        theme_value, type_value = theme_type_pairs[0]
        directory = directory / f"theme={theme_value}" / f"type={type_value}"
    else:
        h = hashlib.new("sha256")
        h.update(str(sorted_theme_type_pairs).encode())
        directory = directory / h.hexdigest()

    clipping_geometry_hash_part = _generate_geometry_hash(geometry_filter)

    pyarrow_filter_hash_part = "nofilter"
    if pyarrow_filters is not None:
        h = hashlib.new("sha256")
        for theme_type_pair in sorted_theme_type_pairs:
            h.update(_get_pyarrow_filter_cache_key(params_per_theme_type_pair[theme_type_pair][1]))
        pyarrow_filter_hash_part = h.hexdigest()[:8]

    hierarchy_hash_part = ""
    if hierarchy_depth is not None:
        h = hashlib.new("sha256")
        for theme_type_pair in sorted_theme_type_pairs:
            h.update(str(params_per_theme_type_pair[theme_type_pair][0]).encode())
        hierarchy_hash_part = f"_h{h.hexdigest()[:8]}"

    include_all_columns_hash_part = ""
    if not include_all_possible_columns:
        include_all_columns_hash_part = "_pruned"

    h = hashlib.new("sha256")
    h.update(str(sorted(kwargs.items())).encode())
    kwargs_hash_part = h.hexdigest()[:8]

    sort_result_part = "_sorted" if sort_result else ""

    return directory / (
        f"{clipping_geometry_hash_part}_{pyarrow_filter_hash_part}_{kwargs_hash_part}"
        f"_wide_form{hierarchy_hash_part}{include_all_columns_hash_part}{sort_result_part}.parquet"
    )


def _prepare_download_parameters_for_all_theme_type_pairs(
    release: str,
    theme_type_pairs: list[tuple[str, str]],
    geometry_filter: BaseGeometry,
    hierarchy_depth: Optional[Union[int, list[Optional[int]]]] = None,
    pyarrow_filters: Optional[list[Union["Expression", None]]] = None,
    verbosity_mode: VERBOSITY_MODE = "transient",
    **kwargs: Any,
) -> list[tuple[list[str], list[str], Optional[PYARROW_FILTER]]]:
    prepared_parameters = []
    with (
        progress_display(verbosity_mode) as display,
        display.bar("Preparing download parameters", step="major") as task,
    ):
        for idx, (theme_value, type_value) in task.track(
            enumerate(theme_type_pairs), len(theme_type_pairs)
        ):
            single_pyarrow_filter = pyarrow_filters[idx] if pyarrow_filters else None
            single_hierarchy_depth = (
                hierarchy_depth[idx] if isinstance(hierarchy_depth, list) else hierarchy_depth
            )
            wide_form_definition = get_theme_type_classification(release=release)[
                (theme_value, type_value)
            ]

            all_hierarchy_columns = _get_hierarchy_columns(
                theme=theme_value, type=type_value, release=release, verbosity_mode="silent"
            )
            depth = wide_form_definition.depth_check_function(
                theme=theme_value,
                type=type_value,
                hierarchy_columns=all_hierarchy_columns,
                depth=single_hierarchy_depth,
                **kwargs,
            )
            hierachy_columns = all_hierarchy_columns[:depth]
            columns_to_download = hierachy_columns

            if wide_form_definition.download_parameters_preparation_function is not None:
                columns_to_download, single_pyarrow_filter = (
                    wide_form_definition.download_parameters_preparation_function(
                        theme=theme_value,
                        type=type_value,
                        geometry_filter=geometry_filter,
                        hierachy_columns=hierachy_columns,
                        pyarrow_filter=single_pyarrow_filter,
                        **kwargs,
                    )
                )

            prepared_parameters.append(
                (hierachy_columns, columns_to_download, single_pyarrow_filter)
            )

    return prepared_parameters


def _combine_multiple_wide_form_files(
    theme_type_pairs: list[tuple[str, str]],
    transformed_wide_form_directory: Path,
    output_path: Path,
    compression: str,
    compression_level: int,
    row_group_size: int,
    working_directory: Union[str, Path],
    fill_missing_with_false: bool = True,
) -> None:
    import pyarrow.parquet as pq

    all_select_columns = []
    subqueries = []

    for theme_value, type_value in theme_type_pairs:
        current_parquet_file = (
            transformed_wide_form_directory / f"{theme_value}_{type_value}.parquet"
        )
        available_columns = [
            col
            for col in pq.read_metadata(current_parquet_file).schema.names
            if col not in (INDEX_COLUMN, GEOMETRY_COLUMN)
        ]

        combined_columns_select = ", ".join(
            f'"{_escape_column_name(column)}"' for column in available_columns
        )

        select_subquery = f"""
        SELECT id, geometry, {combined_columns_select}
        FROM read_parquet('{current_parquet_file}', hive_partitioning=false)
        """

        subqueries.append(select_subquery)
        all_select_columns.extend(available_columns)

    joined_all_select_columns = ", ".join(
        f'COALESCE("{col}", False) AS "{col}"' if fill_missing_with_false else f'"{col}"'
        for col in map(_escape_column_name, sorted(set(all_select_columns)))
    )
    joined_subqueries = " UNION ALL BY NAME ".join(subqueries)

    connection = set_up_duckdb_connection(working_directory)
    query = f"""
    COPY (
        SELECT
            id,
            geometry,
            {joined_all_select_columns}
        FROM (
            {joined_subqueries}
        )
    ) TO '{output_path}' (
        FORMAT 'parquet',
        ROW_GROUP_SIZE {row_group_size},
        COMPRESSION {compression},
        COMPRESSION_LEVEL {compression_level}
    )
    """

    connection.execute(query)
    connection.close()


def _compress_value_columns(
    input_file: Path, output_file: Path, value_columns: Optional[list[str]], working_directory: Path
) -> None:
    connection = set_up_duckdb_connection(working_directory)

    if value_columns is None:
        select_clauses = "*"
    else:
        case_clauses = ", ".join(
            f'CASE WHEN "{column}" THEN {column_idx} ELSE NULL END'
            for column_idx, column in enumerate(value_columns)
        )
        select_clauses = f"""
            {INDEX_COLUMN},
            {GEOMETRY_COLUMN},
            [
                idx FOR idx IN [{case_clauses}]
                IF idx IS NOT NULL
            ] AS column_indexes
        """

    relation = connection.sql(
        f"""
        SELECT {select_clauses}
        FROM read_parquet('{input_file}', hive_partitioning=false)
        """
    )

    relation.to_parquet(str(output_file))


def _decompress_value_columns(
    input_file: Path,
    output_file: Path,
    value_columns: Optional[list[str]],
    working_directory: Path,
    compression: str,
    compression_level: int,
    row_group_size: int,
    verbosity_mode: VERBOSITY_MODE,
) -> None:
    if value_columns is None:
        select_clauses = "*"
    else:
        select_clauses = ", ".join(
            [
                INDEX_COLUMN,
                GEOMETRY_COLUMN,
                *(
                    f'{column_idx} IN column_indexes AS "{column}"'
                    for column_idx, column in enumerate(value_columns)
                ),
            ]
        )

    query = f"""
    SELECT {select_clauses}
    FROM read_parquet('{input_file}', hive_partitioning=false)
    """

    compress_query_with_duckdb(
        query=query,
        parquet_metadata=pq.read_metadata(input_file),
        output_file_path=output_file,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
    )
