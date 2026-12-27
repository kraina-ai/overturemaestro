"""
Data downloader utilities.

Functions used to download Overture Maps data before local filtering.
"""

import multiprocessing
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union, cast, overload

from rq_geo_toolkit.file_utils import atomic_output_path
from rq_geo_toolkit.geoparquet_compression import compress_parquet_with_duckdb
from rq_geo_toolkit.geoparquet_sorting import sort_geoparquet_file_by_geometry

from overturemaestro._constants import (
    GEOMETRY_COLUMN,
    INDEX_COLUMN,
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    PARQUET_ROW_GROUP_SIZE,
)
from overturemaestro._exceptions import MissingColumnError
from overturemaestro.elapsed_time_decorator import show_total_elapsed_time_decorator
from overturemaestro.hierarchy_filter import (
    GroupedHierarchyFilter,
    HierarchyFilter,
    HierarchyFilterValue,
)

if TYPE_CHECKING:  # pragma: no cover
    from pyarrow import Schema
    from pyarrow.compute import Expression
    from shapely.geometry.base import BaseGeometry

    from overturemaestro._rich_progress import VERBOSITY_MODE

PYARROW_EXPRESSION = tuple[Any, Any, Any]
PYARROW_FILTER = Union["Expression", list[PYARROW_EXPRESSION], list[list[PYARROW_EXPRESSION]]]
PYARROW_FILTERS = Union[
    list[Optional[PYARROW_FILTER]], Mapping[tuple[str, str], Optional[PYARROW_FILTER]]
]

__all__ = [
    "download_data",
    "download_data_for_multiple_types",
]


@overload
def download_data_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: "BaseGeometry",
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS],
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]],
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


@overload
def download_data_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: "BaseGeometry",
    release: str,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS],
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]],
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


@overload
def download_data_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: "BaseGeometry",
    release: Optional[str] = None,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS],
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]],
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


@show_total_elapsed_time_decorator(total_steps=2)  # type: ignore[untyped-decorator]
def download_data_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: "BaseGeometry",
    release: Optional[str] = None,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]:
    """
    Downloads the data for the given release for multiple types.

    Args:
        theme_type_pairs (Optional[list[tuple[str, str]]]): Pairs of themes and types of
            the dataset. If None, taken from the hierarchy filter.
        geometry_filter (BaseGeometry): Geometry used to filter data.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        pyarrow_filters (Optional[PYARROW_FILTERS], optional): Pyarrow expressions used to filter
            specific theme type pairs. Can be a list of the same length as the list of theme type
            pairs, or a dictionary with theme type pairs as keys. Pairs missing in the dictionary
            aren't filtered and unused ones are ignored, but they have to exist in the release.
            Defaults to None.
        hierarchy_filter (Optional[Union[HierarchyFilter, GroupedHierarchyFilter]], optional):
            Names from the data hierarchy starting from the theme used to select and filter
            features, e.g. `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`.
            `False` cuts off a name with everything below it. Levels can't be skipped, except for
            places categories, which are passed without nesting, as names from any taxonomy level
            and match the primary category with all its descendants. If theme type pairs are None,
            they are taken from the filter. Otherwise, the filter can only narrow down given pairs.
            Named groups are merged together. Defaults to None.
        columns_to_download (Optional[list[Optional[list[str]]]], optional): A list of pyarrow
            expressions used to filter specific theme type pair. Must be the same length as the list
            of theme type pairs. Defaults to None.
        compression (str, optional): Compression of the final parquet file.
            Check https://duckdb.org/docs/sql/statements/copy#parquet-options for more info.
            Remember to change compression level together with this parameter.
            Defaults to "zstd".
        compression_level (int, optional): Compression level of the final parquet file.
            Check https://duckdb.org/docs/sql/statements/copy#parquet-options for more info.
            Defaults to 3.
        row_group_size (int, optional): Approximate number of rows per row group in the final
            parquet file. Defaults to 100_000.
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

    Returns:
        list[Path]: List of saved Geoparquet files paths.
    """
    import tempfile

    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from overturemaestro._rich_progress import add_steps, progress_display
    from overturemaestro.hierarchy_filter import apply_hierarchy_filter
    from overturemaestro.release_index import get_newest_release_version

    if not release:
        release = get_newest_release_version()

    theme_type_pairs, pyarrow_filters, _ = apply_hierarchy_filter(
        theme_type_pairs=theme_type_pairs,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        release=release,
        include_alternate_categories=False,
    )

    if pyarrow_filters is not None and len(theme_type_pairs) != len(pyarrow_filters):
        raise ValueError("Pyarrow filters length doesn't match length of theme type pairs.")

    if columns_to_download is not None and len(theme_type_pairs) != len(columns_to_download):
        raise ValueError("Columns to download length doesn't match length of theme type pairs.")

    working_directory = Path(working_directory)
    working_directory.mkdir(parents=True, exist_ok=True)

    theme_type_pairs_to_download = []
    pyarrow_filters_list = []
    columns_to_download_list = []
    result_file_paths_to_download = []
    result_files = _get_result_files(
        release=release,
        theme_type_pairs=theme_type_pairs,
        geometry_filter=geometry_filter,
        pyarrow_filters=pyarrow_filters,
        columns_to_download=columns_to_download,
        working_directory=working_directory,
        sort_result=sort_result,
    )
    all_result_file_paths = [result_file_path for result_file_path, _ in result_files]
    for idx, (result_file_path, _pyarrow_filter) in enumerate(result_files):
        if not result_file_path.exists() or ignore_cache:
            theme_type_pairs_to_download.append(theme_type_pairs[idx])
            pyarrow_filters_list.append(_pyarrow_filter)
            columns_to_download_list.append(
                columns_to_download[idx] if columns_to_download else None
            )
            result_file_paths_to_download.append(result_file_path)

    if theme_type_pairs_to_download:
        # every dataset is saved and then sorted or compressed in separate steps
        add_steps(2 * len(theme_type_pairs_to_download))
        with tempfile.TemporaryDirectory(dir=Path(working_directory).resolve()) as tmp_dir_name:
            tmp_dir_path = Path(tmp_dir_name)
            raw_parquet_files_per_pair = _download_data(
                release=release,
                theme_type_pairs=theme_type_pairs_to_download,
                geometry_filter=geometry_filter,
                pyarrow_filters=pyarrow_filters_list,
                columns_to_download=columns_to_download_list,
                working_directory=tmp_dir_path,
                verbosity_mode=verbosity_mode,
                max_workers=max_workers,
            )

            for (theme_value, type_value), result_file_path, raw_parquet_files in zip(
                theme_type_pairs_to_download,
                result_file_paths_to_download,
                raw_parquet_files_per_pair,
            ):
                dataset_name = f"{theme_value}/{type_value}"
                final_dataset = ds.dataset(raw_parquet_files)
                result_file_path.parent.mkdir(exist_ok=True, parents=True)

                merged_parquet_path = tmp_dir_path / f"{result_file_path.stem}_merged.parquet"
                with (
                    progress_display(verbosity_mode) as display,
                    display.spinner(f"Saving final geoparquet file ({dataset_name})", step="major"),
                    pq.ParquetWriter(
                        merged_parquet_path,
                        schema=final_dataset.schema,
                        compression=PARQUET_COMPRESSION,
                    ) as writer,
                ):
                    for batch in final_dataset.to_batches(batch_size=PARQUET_ROW_GROUP_SIZE):
                        writer.write_batch(batch, row_group_size=PARQUET_ROW_GROUP_SIZE)

                if sort_result:
                    total_rows = pq.read_metadata(merged_parquet_path).num_rows
                    with (
                        progress_display(verbosity_mode) as display,
                        display.bar(
                            f"Sorting result file by geometry ({dataset_name})",
                            total_rows,
                            step="major",
                        ) as bar,
                    ):
                        sort_geoparquet_file_by_geometry(
                            input_file_path=merged_parquet_path,
                            output_file_path=result_file_path,
                            sort_extent=geometry_filter.bounds,
                            compression=compression,
                            compression_level=compression_level,
                            row_group_size=row_group_size,
                            working_directory=working_directory,
                            verbosity_mode=verbosity_mode,
                            progress_callback=bar.update,
                        )
                        bar.update(total_rows)
                else:
                    with (
                        progress_display(verbosity_mode) as display,
                        display.spinner(f"Compressing result file ({dataset_name})", step="major"),
                    ):
                        compress_parquet_with_duckdb(
                            input_file_path=merged_parquet_path,
                            output_file_path=result_file_path,
                            compression=compression,
                            compression_level=compression_level,
                            row_group_size=row_group_size,
                            working_directory=working_directory,
                            verbosity_mode=verbosity_mode,
                        )

    return all_result_file_paths


def _get_result_files(
    release: str,
    theme_type_pairs: list[tuple[str, str]],
    geometry_filter: "BaseGeometry",
    pyarrow_filters: Optional[list[Optional[PYARROW_FILTER]]],
    columns_to_download: Optional[list[Optional[list[str]]]],
    working_directory: Path,
    sort_result: bool,
) -> list[tuple[Path, Optional["Expression"]]]:
    from pyarrow.parquet import filters_to_expression

    result_files = []
    for idx, (theme_value, type_value) in enumerate(theme_type_pairs):
        _pyarrow_filter = pyarrow_filters[idx] if pyarrow_filters else None
        if _pyarrow_filter is not None:
            _pyarrow_filter = filters_to_expression(_pyarrow_filter)

        result_file_path = working_directory / _generate_result_file_path(
            release=release,
            theme=theme_value,
            type=type_value,
            geometry_filter=geometry_filter,
            pyarrow_filter=_pyarrow_filter,
            columns_to_download=columns_to_download[idx] if columns_to_download else None,
            sort_result=sort_result,
        )
        result_files.append((result_file_path, _pyarrow_filter))

    return result_files


@overload
def download_data(
    theme: str,
    type: str,
    geometry_filter: "BaseGeometry",
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


@overload
def download_data(
    theme: str,
    type: str,
    geometry_filter: "BaseGeometry",
    release: str,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


@overload
def download_data(
    theme: str,
    type: str,
    geometry_filter: "BaseGeometry",
    release: Optional[str] = None,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


@show_total_elapsed_time_decorator(total_steps=4)  # type: ignore[untyped-decorator]
def download_data(
    theme: str,
    type: str,
    geometry_filter: "BaseGeometry",
    release: Optional[str] = None,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Optional[Union[str, Path]] = None,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: "VERBOSITY_MODE" = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path:
    """
    Downloads the data for the given release.

    Args:
        theme (str): Theme of the dataset.
        type (str): Type of the dataset.
        geometry_filter (BaseGeometry): Geometry used to filter data.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        pyarrow_filter (Optional[PYARROW_FILTER], optional): Filters to apply on a pyarrow dataset.
            Can be pyarrow.compute.Expression or List[Tuple] or List[List[Tuple]]. Defaults to None.
        hierarchy_filter (Optional[HierarchyFilterValue], optional): Names from the data
            hierarchy below the given type used to filter features, e.g. `["bridge", "power"]`
            for base/infrastructure or `{"road": ["primary", "secondary"]}` for
            transportation/segment. `False` cuts off a name with everything below it. Levels can't
            be skipped, except for places categories, which are passed without nesting, as names
            from any taxonomy level and match the primary category with all its descendants.
            Combined with the pyarrow filter. Defaults to None.
        columns_to_download (Optional[list[str]], optional): List of columns to download.
            Automatically adds geometry column to the list. If None, will download all columns.
            Defaults to None.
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

    Returns:
        Path: Saved Geoparquet file path.
    """
    import tempfile

    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from overturemaestro._rich_progress import progress_display
    from overturemaestro.release_index import get_newest_release_version

    if not release:
        release = get_newest_release_version()

    working_directory = Path(working_directory)
    working_directory.mkdir(parents=True, exist_ok=True)

    if hierarchy_filter is not None:
        from overturemaestro.hierarchy_filter import apply_hierarchy_filter

        _, pyarrow_filters, _ = apply_hierarchy_filter(
            theme_type_pairs=[(theme, type)],
            pyarrow_filters=[pyarrow_filter],
            hierarchy_filter={theme: {type: hierarchy_filter}},
            release=release,
            include_alternate_categories=False,
        )
        pyarrow_filter = pyarrow_filters[0] if pyarrow_filters else None

    if pyarrow_filter is not None:
        from pyarrow.parquet import filters_to_expression

        pyarrow_filter = filters_to_expression(pyarrow_filter)

    if result_file_path is None:
        result_file_path = working_directory / _generate_result_file_path(
            release=release,
            theme=theme,
            type=type,
            geometry_filter=geometry_filter,
            pyarrow_filter=pyarrow_filter,
            columns_to_download=columns_to_download,
            sort_result=sort_result,
        )

    result_file_path = Path(result_file_path)

    if not result_file_path.exists() or ignore_cache:
        with tempfile.TemporaryDirectory(dir=Path(working_directory).resolve()) as tmp_dir_name:
            tmp_dir_path = Path(tmp_dir_name)
            raw_parquet_files = _download_data(
                release=release,
                theme_type_pairs=[(theme, type)],
                geometry_filter=geometry_filter,
                pyarrow_filters=[pyarrow_filter],
                columns_to_download=[columns_to_download],
                working_directory=tmp_dir_path,
                verbosity_mode=verbosity_mode,
                max_workers=max_workers,
            )[0]

            final_dataset = ds.dataset(raw_parquet_files)

            result_file_path.parent.mkdir(exist_ok=True, parents=True)

            merged_parquet_path = tmp_dir_path / f"{result_file_path.stem}_merged.parquet"
            with (
                progress_display(verbosity_mode) as display,
                display.spinner("Saving final geoparquet file", step="major"),
                pq.ParquetWriter(
                    merged_parquet_path,
                    schema=final_dataset.schema,
                    compression=PARQUET_COMPRESSION,
                ) as writer,
            ):
                for batch in final_dataset.to_batches(batch_size=PARQUET_ROW_GROUP_SIZE):
                    writer.write_batch(batch, row_group_size=PARQUET_ROW_GROUP_SIZE)

            if sort_result:
                total_rows = pq.read_metadata(merged_parquet_path).num_rows
                with (
                    progress_display(verbosity_mode) as display,
                    display.bar("Sorting result file by geometry", total_rows, step="major") as bar,
                ):
                    sort_geoparquet_file_by_geometry(
                        input_file_path=merged_parquet_path,
                        output_file_path=result_file_path,
                        sort_extent=geometry_filter.bounds,
                        compression=compression,
                        compression_level=compression_level,
                        row_group_size=row_group_size,
                        working_directory=working_directory,
                        verbosity_mode=verbosity_mode,
                        progress_callback=bar.update,
                    )
                    bar.update(total_rows)
            else:
                with (
                    progress_display(verbosity_mode) as display,
                    display.spinner("Compressing result file", step="major"),
                ):
                    compress_parquet_with_duckdb(
                        input_file_path=merged_parquet_path,
                        output_file_path=result_file_path,
                        compression=compression,
                        compression_level=compression_level,
                        row_group_size=row_group_size,
                        working_directory=working_directory,
                        verbosity_mode=verbosity_mode,
                    )

    return result_file_path


@show_total_elapsed_time_decorator  # type: ignore[untyped-decorator]
def _download_data(
    release: str,
    theme_type_pairs: list[tuple[str, str]],
    geometry_filter: "BaseGeometry",
    pyarrow_filters: Optional[list[Union["Expression", None]]],
    columns_to_download: Optional[list[Optional[list[str]]]],
    working_directory: Path,
    verbosity_mode: "VERBOSITY_MODE",
    max_workers: Optional[int],
) -> list[list[Path]]:
    from overturemaestro._rich_progress import add_steps, is_in_step_group

    if pyarrow_filters is not None and len(theme_type_pairs) != len(pyarrow_filters):
        raise ValueError("Pyarrow filters length doesn't match length of theme type pairs.")

    if columns_to_download is not None and len(theme_type_pairs) != len(columns_to_download):
        raise ValueError("Columns to download length doesn't match length of theme type pairs.")

    # force tuple structure
    theme_type_pairs = [(theme_value, type_value) for theme_value, type_value in theme_type_pairs]

    all_row_groups_to_download = _prepare_row_groups_for_download(
        release=release,
        theme_type_pairs=theme_type_pairs,
        geometry_filter=geometry_filter,
        pyarrow_filters=pyarrow_filters,
        columns_to_download=columns_to_download,
        verbosity_mode=verbosity_mode,
    )

    if is_in_step_group() and all_row_groups_to_download:
        # downloaded data is filtered by geometry in three steps of the outer group, not in a
        # single skipped one, and the total can't change after the group shows its first step
        add_steps(2)

    downloaded_parquet_files = _download_prepared_row_groups(
        all_row_groups_to_download=all_row_groups_to_download,
        theme_type_pairs=theme_type_pairs,
        geometry_filter=geometry_filter,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
    )

    filtered_parquet_files = _filter_downloaded_files(
        downloaded_parquet_files=downloaded_parquet_files,
        theme_type_pairs=theme_type_pairs,
        geometry_filter=geometry_filter,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
    )

    grouped_parquet_paths = _group_parquet_files(
        filtered_parquet_files=filtered_parquet_files,
        release=release,
        theme_type_pairs=theme_type_pairs,
        columns_to_download=columns_to_download,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
    )

    return grouped_parquet_paths


def _prepare_row_groups_for_download(
    release: str,
    theme_type_pairs: list[tuple[str, str]],
    geometry_filter: "BaseGeometry",
    pyarrow_filters: Optional[list[Union["Expression", None]]],
    columns_to_download: Optional[list[Optional[list[str]]]],
    verbosity_mode: "VERBOSITY_MODE",
) -> list[dict[str, Any]]:
    from overturemaestro.release_index import load_release_index

    all_row_groups_to_download = []

    for idx, (theme_value, type_value) in enumerate(theme_type_pairs):
        dataset_index = load_release_index(
            release=release,
            theme=theme_value,
            type=type_value,
            geometry_filter=geometry_filter,
            verbosity_mode=verbosity_mode,
        )

        row_groups_to_download = (
            dataset_index[["filename", "row_group"]].drop_duplicates().to_dict(orient="records")
        )

        _pyarrow_filter = pyarrow_filters[idx] if pyarrow_filters else None
        _columns_to_download = columns_to_download[idx] if columns_to_download else None

        for row_group_to_download in row_groups_to_download:
            row_group_to_download["theme"] = theme_value
            row_group_to_download["type"] = type_value
            row_group_to_download["user_defined_pyarrow_filter"] = _pyarrow_filter
            row_group_to_download["columns_to_download"] = _columns_to_download

        all_row_groups_to_download.extend(row_groups_to_download)

    return all_row_groups_to_download


def _download_prepared_row_groups(
    all_row_groups_to_download: list[dict[str, Any]],
    theme_type_pairs: list[tuple[str, str]],
    geometry_filter: "BaseGeometry",
    working_directory: Path,
    verbosity_mode: "VERBOSITY_MODE",
    max_workers: Optional[int],
) -> list[Path]:
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    from overturemaestro._rich_progress import progress_display, skip_step

    total_row_groups = len(all_row_groups_to_download)
    theme_type_task_description = (
        f"{theme_type_pairs[0][0]}/{theme_type_pairs[0][1]}"
        if len(theme_type_pairs) == 1
        else f"{len(theme_type_pairs)} datasets"
    )

    if total_row_groups == 0:
        skip_step(f"Downloading parquet files ({theme_type_task_description})")
        return []

    min_no_workers = 8
    no_workers = min(
        max(min_no_workers, multiprocessing.cpu_count() + 4), 32
    )  # minimum 8 workers, but not more than 32

    if max_workers:
        no_workers = min(max_workers, no_workers)

    with (
        progress_display(verbosity_mode) as display,
        display.bar(
            f"Downloading parquet files ({theme_type_task_description})", step="major"
        ) as task,
        ProcessPoolExecutor(
            max_workers=min(no_workers, total_row_groups),
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex,
    ):
        fn = partial(
            _download_single_parquet_row_group_multiprocessing,
            bbox=geometry_filter.bounds,
            working_directory=working_directory,
        )
        downloaded_parquet_files = list(
            task.track(
                ex.map(
                    fn,
                    all_row_groups_to_download,
                    chunksize=1,
                ),
                total_row_groups,
            )
        )

    return downloaded_parquet_files


def _filter_downloaded_files(
    downloaded_parquet_files: list[Path],
    theme_type_pairs: list[tuple[str, str]],
    geometry_filter: "BaseGeometry",
    working_directory: Path,
    verbosity_mode: "VERBOSITY_MODE",
    max_workers: Optional[int],
) -> list[Path]:
    from functools import partial

    from overturemaestro._parquet_multiprocessing import map_parquet_dataset
    from overturemaestro._rich_progress import skip_step

    theme_type_task_description = (
        f"{theme_type_pairs[0][0]}/{theme_type_pairs[0][1]}"
        if len(theme_type_pairs) == 1
        else f"{len(theme_type_pairs)} datasets"
    )
    if downloaded_parquet_files:
        destination_path = working_directory / Path("intersected_data")
        fn = partial(_filter_data_properly, geometry_filter=geometry_filter)
        map_parquet_dataset(
            dataset_path=downloaded_parquet_files,
            destination_path=destination_path,
            function=fn,
            progress_description=f"Filtering data by geometry ({theme_type_task_description})",
            report_progress_as_text=False,
            verbosity_mode=verbosity_mode,
            max_workers=max_workers,
        )

        filtered_parquet_files = list(destination_path.glob("**/*.parquet"))
    else:
        skip_step("Filtering data")
        filtered_parquet_files = downloaded_parquet_files

    return filtered_parquet_files


def _group_parquet_files(
    filtered_parquet_files: list[Path],
    release: str,
    theme_type_pairs: list[tuple[str, str]],
    columns_to_download: Optional[list[Optional[list[str]]]],
    working_directory: Path,
    verbosity_mode: "VERBOSITY_MODE",
) -> list[list[Path]]:
    if len(theme_type_pairs) == 1:
        grouped_parquet_paths = [filtered_parquet_files]
    else:
        grouped_parquet_paths = [[] for _ in theme_type_pairs]
        for parquet_file in filtered_parquet_files:
            import pyarrow.parquet as pq

            metadata = pq.read_schema(parquet_file).metadata
            theme_value = metadata[b"_theme"].decode()
            type_value = metadata[b"_type"].decode()
            idx = theme_type_pairs.index((theme_value, type_value))
            grouped_parquet_paths[idx].append(parquet_file)

    # Check for empty files
    for idx, (theme_value, type_value) in enumerate(theme_type_pairs):
        if not grouped_parquet_paths[idx]:
            grouped_parquet_paths[idx].append(
                _generate_empty_file(
                    theme=theme_value,
                    type=type_value,
                    release=release,
                    columns_to_download=(
                        columns_to_download[idx] if columns_to_download is not None else None
                    ),
                    working_directory=working_directory,
                    verbosity_mode=verbosity_mode,
                )
            )

    return grouped_parquet_paths


def _generate_empty_file(
    theme: str,
    type: str,
    release: str,
    columns_to_download: Optional[list[str]],
    working_directory: Path,
    verbosity_mode: "VERBOSITY_MODE",
) -> Path:
    import pyarrow as pa
    import pyarrow.fs as fs
    import pyarrow.parquet as pq

    from overturemaestro._rich_progress import progress_display
    from overturemaestro.release_index import load_release_index

    result_file_path = working_directory / f"empty_{theme}_{type}.parquet"
    result_file_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        progress_display(verbosity_mode) as display,
        display.spinner(f"Preparing empty file ({theme}/{type})"),
    ):
        index = load_release_index(release=release, theme=theme, type=type, verbosity_mode="silent")
        remote_file = index.iloc[0].filename

        schema = pq.read_schema(
            remote_file, filesystem=fs.S3FileSystem(anonymous=True, region="us-west-2")
        )

        geoarrow_full_schema = _mark_geometry_as_geoarrow(schema)
        metadata = geoarrow_full_schema.metadata or {}

        spark_keys_to_drop = [
            key for key in metadata.keys() if key.decode().startswith("org.apache.spark.")
        ]

        for key in spark_keys_to_drop:
            del metadata[key]

        metadata["_theme"] = theme
        metadata["_type"] = type
        geoarrow_full_schema = geoarrow_full_schema.with_metadata(metadata)
        geoarrow_schema_filtered = geoarrow_full_schema

        if columns_to_download:
            nonexistent_columns = set(columns_to_download).difference(geoarrow_full_schema.names)

            if nonexistent_columns:
                raise MissingColumnError(
                    f"Cannot download given columns: {', '.join(sorted(nonexistent_columns))}"
                )

            # copied, so the list of the caller isn't changed
            columns_to_download = list(columns_to_download)
            if INDEX_COLUMN not in columns_to_download:
                columns_to_download.append(INDEX_COLUMN)

            if GEOMETRY_COLUMN not in columns_to_download:
                columns_to_download.append(GEOMETRY_COLUMN)

            # Reorder list of columns to download to match pyarrow schema
            columns_to_download = [
                column_name
                for column_name in geoarrow_full_schema.names
                if column_name in columns_to_download
            ]

            # Remove unused columns from schema
            for column_name in geoarrow_schema_filtered.names:
                if column_name in columns_to_download:
                    continue
                geoarrow_schema_filtered = geoarrow_schema_filtered.remove(
                    geoarrow_schema_filtered.get_field_index(column_name)
                )

        with atomic_output_path(result_file_path) as tmp_result_file_path:
            pq.write_table(
                table=pa.Table.from_pylist([], schema=geoarrow_schema_filtered),
                where=tmp_result_file_path,
            )

    return result_file_path


def _download_single_parquet_row_group_multiprocessing(
    params: dict[str, Any],
    bbox: tuple[float, float, float, float],
    working_directory: Path,
) -> Path:
    from pyarrow.lib import ArrowInvalid

    retries = 10
    while retries > 0:
        try:
            downloaded_path = _download_single_parquet_row_group(
                **params,
                bbox=bbox,
                working_directory=working_directory,
            )
            return downloaded_path
        except (MissingColumnError, ArrowInvalid):
            raise
        except Exception:  # pragma: no cover
            retries -= 1
            if retries == 0:
                raise

    raise Exception()


def _download_single_parquet_row_group(
    theme: str,
    type: str,
    filename: str,
    row_group: int,
    bbox: tuple[float, float, float, float],
    user_defined_pyarrow_filter: Optional["Expression"],
    columns_to_download: Optional[list[str]],
    working_directory: Path,
) -> Path:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.fs as fs
    import pyarrow.parquet as pq

    xmin, ymin, xmax, ymax = bbox
    # inclusive, like the `intersects` predicate of the exact filter applied later
    pyarrow_filter = (
        (pc.field("bbox", "xmin") <= xmax)
        & (pc.field("bbox", "xmax") >= xmin)
        & (pc.field("bbox", "ymin") <= ymax)
        & (pc.field("bbox", "ymax") >= ymin)
    )

    if user_defined_pyarrow_filter is not None:
        pyarrow_filter = pyarrow_filter & user_defined_pyarrow_filter

    fragment_manual = ds.ParquetFileFormat().make_fragment(
        file=filename,
        filesystem=fs.S3FileSystem(anonymous=True, region="us-west-2"),
        row_groups=[row_group],
    )
    geoarrow_full_schema = _mark_geometry_as_geoarrow(fragment_manual.physical_schema)
    metadata = geoarrow_full_schema.metadata or {}

    spark_keys_to_drop = [
        key for key in metadata.keys() if key.decode().startswith("org.apache.spark.")
    ]

    for key in spark_keys_to_drop:
        del metadata[key]

    metadata["_theme"] = theme
    metadata["_type"] = type
    geoarrow_full_schema = geoarrow_full_schema.with_metadata(metadata)
    geoarrow_schema_filtered = geoarrow_full_schema

    if columns_to_download:
        nonexistent_columns = set(columns_to_download).difference(geoarrow_full_schema.names)

        if nonexistent_columns:
            raise MissingColumnError(
                f"Cannot download given columns: {', '.join(sorted(nonexistent_columns))}"
            )

        if INDEX_COLUMN not in columns_to_download:
            columns_to_download.append(INDEX_COLUMN)

        if GEOMETRY_COLUMN not in columns_to_download:
            columns_to_download.append(GEOMETRY_COLUMN)

        # Reorder list of columns to download to match pyarrow schema
        columns_to_download = [
            column_name
            for column_name in geoarrow_full_schema.names
            if column_name in columns_to_download
        ]

        # Remove unused columns from schema
        for column_name in geoarrow_schema_filtered.names:
            if column_name in columns_to_download:
                continue
            geoarrow_schema_filtered = geoarrow_schema_filtered.remove(
                geoarrow_schema_filtered.get_field_index(column_name)
            )

    file_path = working_directory / _generate_row_group_file_name(filename, row_group, bbox)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with pq.ParquetWriter(
        file_path, _update_geoparquet_metadata(geoarrow_schema_filtered)
    ) as writer:
        writer.write_table(
            fragment_manual.scanner(
                schema=geoarrow_full_schema,
                columns=columns_to_download or None,
                filter=pyarrow_filter,
            ).to_table()
        )

    return file_path


def _mark_geometry_as_geoarrow(schema: "Schema") -> "Schema":
    """Add GeoArrow extension name to the metadata of the geometry column."""
    field_index = schema.get_field_index(GEOMETRY_COLUMN)
    geometry_field = schema.field(field_index).with_metadata(
        {b"ARROW:extension:name": b"geoarrow.wkb"}
    )
    return schema.set(field_index, geometry_field)


def _update_geoparquet_metadata(schema: "Schema") -> "Schema":
    """
    Adjust GeoParquet metadata of the source file to a file with a part of its rows.

    Bounding box of the whole source file is removed, since it's no longer valid. Column with
    bounding boxes of single rows is added as a covering, if available, to speed up spatial filters.
    """
    import json

    geo_metadata = json.loads(schema.metadata[b"geo"])
    geometry_metadata = geo_metadata["columns"][GEOMETRY_COLUMN]
    geometry_metadata.pop("bbox", None)
    if "bbox" in schema.names:
        geometry_metadata["covering"] = {
            "bbox": {key: ["bbox", key] for key in ("xmin", "ymin", "xmax", "ymax")}
        }

    return schema.with_metadata({**schema.metadata, b"geo": json.dumps(geo_metadata).encode()})


def _generate_row_group_file_name(
    filename: str,
    row_group: int,
    bbox: tuple[float, float, float, float],
) -> Path:
    import hashlib

    h = hashlib.new("sha256")
    h.update(",".join(str(round(value, 7)) for value in bbox).encode())
    bbox_hash_part = h.hexdigest()

    stripped_filename_part = Path(filename.split("/", 2)[-1])
    stem = stripped_filename_part.stem.split(".")[0]
    stem = f"{stem}_{row_group}_{bbox_hash_part[:8]}"
    return stripped_filename_part.with_stem(stem)


def _generate_result_file_path(
    release: str,
    theme: str,
    type: str,
    geometry_filter: "BaseGeometry",
    pyarrow_filter: Optional["Expression"],
    columns_to_download: Optional[list[str]],
    sort_result: bool,
    # keep_all_tags: bool,
    # explode_tags: bool,
    # filter_osm_ids: list[str],
    # save_as_wkt: bool,
) -> Path:
    import hashlib

    clipping_geometry_hash_part = _generate_geometry_hash(geometry_filter)

    pyarrow_filter_hash_part = "nofilter"
    if pyarrow_filter is not None:
        h = hashlib.new("sha256")
        h.update(_get_pyarrow_filter_cache_key(pyarrow_filter))
        pyarrow_filter_hash_part = h.hexdigest()[:8]

    columns_hash_part = ""
    if columns_to_download is not None:
        h = hashlib.new("sha256")
        h.update(str(sorted(columns_to_download)).encode())
        columns_hash_part = f"_{h.hexdigest()[:8]}"

    sort_result_part = "_sorted" if sort_result else ""

    return (
        Path(release)
        / f"theme={theme}"
        / f"type={type}"
        / (
            f"{clipping_geometry_hash_part}_{pyarrow_filter_hash_part}"
            f"{columns_hash_part}{sort_result_part}.parquet"
        )
    )


def _get_pyarrow_filter_cache_key(pyarrow_filter: Optional["Expression"]) -> bytes:
    import pickle

    text = str(pyarrow_filter)
    # pyarrow shortens long lists of values in the text, so different filters could look the same
    return pickle.dumps(pyarrow_filter) if "..." in text else text.encode()


def _generate_geometry_hash(geometry_filter: "BaseGeometry") -> str:
    import hashlib

    import shapely.wkt as wktlib

    oriented_geometry = _get_oriented_geometry_filter(geometry_filter)
    h = hashlib.new("sha256")
    h.update(wktlib.dumps(oriented_geometry).encode())
    clipping_geometry_hash_part = h.hexdigest()

    return clipping_geometry_hash_part[:8]


def _get_oriented_geometry_filter(geometry_filter: "BaseGeometry") -> "BaseGeometry":
    import itertools

    from shapely import LinearRing, Polygon
    from shapely.geometry.base import BaseMultipartGeometry

    geometry = geometry_filter

    if isinstance(geometry, LinearRing):
        # https://stackoverflow.com/a/73073112/7766101
        new_coords = []
        if geometry.is_ccw:
            perimeter = list(geometry.coords)
        else:
            perimeter = list(geometry.coords)[::-1]
        smallest_point = min(perimeter)
        double_iteration = itertools.chain(perimeter[:-1], perimeter)
        for point in double_iteration:
            if point == smallest_point:
                new_coords.append((round(point[0], 7), round(point[1], 7)))
                while len(new_coords) < len(perimeter):
                    next_point = next(double_iteration)
                    new_coords.append((round(next_point[0], 7), round(next_point[1], 7)))
                break
        return LinearRing(new_coords)
    if isinstance(geometry, Polygon):
        oriented_exterior = _get_oriented_geometry_filter(geometry.exterior)
        oriented_interiors = [
            cast("BaseGeometry", _get_oriented_geometry_filter(interior))
            for interior in geometry.interiors
        ]
        return Polygon(
            oriented_exterior,
            sorted(oriented_interiors, key=lambda geom: (geom.centroid.x, geom.centroid.y)),
        )
    elif isinstance(geometry, BaseMultipartGeometry):
        oriented_geoms = [
            cast("BaseGeometry", _get_oriented_geometry_filter(geom)) for geom in geometry.geoms
        ]
        return geometry.__class__(
            sorted(oriented_geoms, key=lambda geom: (geom.centroid.x, geom.centroid.y))
        )

    return geometry


def _filter_data_properly(
    parquet_filename: str,
    parquet_row_group: int,
    pyarrow_table: Any,
    geometry_filter: "BaseGeometry",
) -> Any:
    import geopandas as gpd
    from geoarrow.rust.core import GeoArray
    from shapely import STRtree

    matching_indexes = STRtree(
        gpd.GeoSeries.from_arrow(
            GeoArray.from_arrow(pyarrow_table[GEOMETRY_COLUMN].combine_chunks())
        )
    ).query(geometry_filter, predicate="intersects")
    return pyarrow_table.take(matching_indexes)
