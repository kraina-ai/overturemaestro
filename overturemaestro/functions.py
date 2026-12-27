"""
Functions.

This module contains helper functions to simplify the usage.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Optional, Union, overload

import geopandas as gpd
from shapely import box
from shapely.geometry.base import BaseGeometry

from overturemaestro._constants import (
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    PARQUET_ROW_GROUP_SIZE,
)
from overturemaestro._rich_progress import VERBOSITY_MODE
from overturemaestro.data_downloader import (
    PYARROW_FILTER,
    PYARROW_FILTERS,
    download_data,
    download_data_for_multiple_types,
)
from overturemaestro.geopandas_io import geodataframe_from_parquet
from overturemaestro.hierarchy_filter import (
    GroupedHierarchyFilter,
    HierarchyFilter,
    HierarchyFilterValue,
    resolve_hierarchy_filter,
)
from overturemaestro.release_index import get_newest_release_version

__all__ = [
    "convert_bounding_box_to_parquet",
    "convert_bounding_box_to_parquet_for_hierarchy_filter",
    "convert_bounding_box_to_parquet_for_multiple_types",
    "convert_bounding_box_to_geodataframe",
    "convert_bounding_box_to_geodataframe_for_hierarchy_filter",
    "convert_bounding_box_to_geodataframe_for_multiple_types",
    "convert_geometry_to_parquet",
    "convert_geometry_to_parquet_for_hierarchy_filter",
    "convert_geometry_to_parquet_for_multiple_types",
    "convert_geometry_to_geodataframe",
    "convert_geometry_to_geodataframe_for_hierarchy_filter",
    "convert_geometry_to_geodataframe_for_multiple_types",
]

# TODO: add debug_memory, debug_times
# TODO: prepare examples


@overload
def convert_geometry_to_parquet(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


@overload
def convert_geometry_to_parquet(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


@overload
def convert_geometry_to_parquet(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


def convert_geometry_to_parquet(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path:
    """
    Get a GeoParquet file with Overture Maps data within given geometry.

    Automatically downloads Overture Maps dataset for a given release and theme/type
    in a concurrent manner and returns a single file as a result.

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
        Path: Path to the generated GeoParquet file.

    Examples:
        Get buildings in the center of London.

        >>> import overturemaestro as om
        >>> from shapely import box
        >>> london_bbox = box(-0.120077, 51.498164, -0.090809, 51.508849)
        >>> gpq_path = om.convert_geometry_to_parquet(
        ...     theme="buildings",
        ...     type="building",
        ...     geometry_filter=london_bbox,
        ... ) # doctest: +IGNORE_RESULT
        >>> gpq_path.as_posix() # doctest: +IGNORE_RESULT
        'files/2024-08-20.0/theme=buildings/type=building/7ed11f0d_nofilter_sorted.parquet'

        Inspect the content
        >>> import geopandas as gpd
        >>> gdf = gpd.read_parquet(gpq_path)
        >>> len(gdf) # doctest: +IGNORE_RESULT
        1863
        >>> list(gdf.columns) # doctest: +IGNORE_RESULT
        ['id', 'geometry', 'bbox', 'version', 'sources', 'subtype', 'class', 'names', 'level',
        'has_parts', 'height', 'is_underground', 'num_floors', 'num_floors_underground',
        'min_height', 'min_floor', 'facade_color', 'facade_material', 'roof_material', 'roof_shape',
        'roof_direction', 'roof_orientation', 'roof_color', 'roof_height', 'theme', 'type']

        Download museums in the same area from places dataset with a filter.

        >>> gpq_path = om.convert_geometry_to_parquet(
        ...     # release="2024-08-20.0", # you can pass release version explicitly
        ...     theme="places",
        ...     type="place",
        ...     geometry_filter=london_bbox,
        ...     pyarrow_filter=[[
        ...         (("taxonomy", "primary"), "=", "museum"),
        ...         ("confidence", ">", 0.95),
        ...     ]],
        ... ) # doctest: +IGNORE_RESULT
        >>> gdf = gpd.read_parquet(gpq_path) # doctest: +IGNORE_RESULT
        >>> len(gdf) # doctest: +IGNORE_RESULT
        5
        >>> gdf[["id", "names", "confidence"]] # doctest: +IGNORE_RESULT
                                         id                               names  confidence
        0  08f194ad1499c8b1038ff3e213d81456  {'primary': 'Florence Nightinga...    0.982253
        1  08f194ad149044c6037575af3681766f  {'primary': 'Philip Simpson Des...    0.969941
        2  08f194ad32a0d494030fdddc1b405fb1  {'primary': 'Shakespeare's Glob...    0.991993
        3  08f194ad30695784036410e184708927  {'primary': 'Clink Street Londo...    0.965185
        4  08f194ad30690a42034312e00c0254a2  {'primary': 'The Clink Prison M...    0.982253
    """
    return download_data(
        release=release,
        theme=theme,
        type=type,
        geometry_filter=geometry_filter,
        pyarrow_filter=pyarrow_filter,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        result_file_path=result_file_path,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )


@overload
def convert_geometry_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


@overload
def convert_geometry_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    release: str,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


@overload
def convert_geometry_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


def convert_geometry_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]:
    """
    Get GeoParquet files with Overture Maps data within given geometry for multiple types.

    Automatically downloads Overture Maps dataset for a given release and theme/type pairs
    in a concurrent manner and returns a list of files as a result.

    Order of paths is the same as the input theme_type_pairs list.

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
        list[Path]: List of paths to the generated GeoParquet files.
    """
    return download_data_for_multiple_types(
        theme_type_pairs=theme_type_pairs,
        geometry_filter=geometry_filter,
        release=release,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )


@overload
def convert_geometry_to_geodataframe(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame: ...


@overload
def convert_geometry_to_geodataframe(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
    release: str,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame: ...


@overload
def convert_geometry_to_geodataframe(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame: ...


def convert_geometry_to_geodataframe(
    theme: str,
    type: str,
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame:
    """
    Get a GeoDataFrame with Overture Maps data within given geometry.

    Automatically downloads Overture Maps dataset for a given release and theme/type
    in a concurrent manner and returns a single GeoDataFrame as a result.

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
        gpd.GeoDataFrame: GeoDataFrame with Overture Maps features.

    Examples:
        Get buildings in the center of London.

        >>> import overturemaestro as om
        >>> from shapely import box
        >>> london_bbox = box(-0.120077, 51.498164, -0.090809, 51.508849)
        >>> gdf = om.convert_geometry_to_geodataframe(
        ...     theme="buildings",
        ...     type="building",
        ...     geometry_filter=london_bbox,
        ... ) # doctest: +IGNORE_RESULT
        >>> gdf[['names', 'subtype']].sort_index() # doctest: +IGNORE_RESULT
                                                                       names       subtype
        id
        08b194ad14804fff0200fea269f9879c  {'primary': 'Park Plaza London ...          None
        08b194ad14812fff02006b5f7b4749e1                                None          None
        08b194ad14814fff02002e44dac80f43  {'primary': 'The Barn', 'common...  agricultural
        08b194ad14814fff0200c77856a66cd7                                None          None
        08b194ad14814fff0200dbc14b9a6d57                                None          None
        ...                                                              ...           ...
        08b194ad33db2fff02006a3ce00700f9  {'primary': 'citizenM hotel Lon...          None
        08b194ad33db3fff02008b05d22745ed  {'primary': 'Metal Box Factory'...          None
        08b194ad33db4fff0200cb2043a25c3c                                None    commercial
        08b194ad33db4fff0200f2ead15d53ac                                None   residential
        08b194ad33db5fff02005eaafd2ff033  {'primary': 'Cooper & Southwark...    commercial
        <BLANKLINE>
        [1863 rows x 2 columns]

        Download museums in the same area from places dataset with a filter.

        >>> gdf = om.convert_geometry_to_geodataframe(
        ...     # release="2024-08-20.0", # you can pass release version explicitly
        ...     theme="places",
        ...     type="place",
        ...     geometry_filter=london_bbox,
        ...     pyarrow_filter=[[
        ...         (("taxonomy", "primary"), "=", "museum"),
        ...         ("confidence", ">", 0.95),
        ...     ]],
        ... ) # doctest: +IGNORE_RESULT
        >>> gdf[["names", "confidence"]].sort_values(
        ...     by='confidence', ascending=False
        ... ) # doctest: +IGNORE_RESULT
                                                                       names  confidence
        id
        08f194ad32a0d494030fdddc1b405fb1  {'primary': 'Shakespeare's Glob...    0.991993
        08f194ad1499c8b1038ff3e213d81456  {'primary': 'Florence Nightinga...    0.982253
        08f194ad30690a42034312e00c0254a2  {'primary': 'The Clink Prison M...    0.982253
        08f194ad149044c6037575af3681766f  {'primary': 'Philip Simpson Des...    0.969941
        08f194ad30695784036410e184708927  {'primary': 'Clink Street Londo...    0.965185
    """
    parsed_geoparquet_file = download_data(
        theme=theme,
        type=type,
        geometry_filter=geometry_filter,
        release=release,
        pyarrow_filter=pyarrow_filter,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )
    return geodataframe_from_parquet(parsed_geoparquet_file)


@overload
def convert_geometry_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]: ...


@overload
def convert_geometry_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
    release: str,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]: ...


@overload
def convert_geometry_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]: ...


def convert_geometry_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    geometry_filter: BaseGeometry,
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]:
    """
    Get GeoDataFrames list with Overture Maps data within given geometry for multiple types.

    Automatically downloads Overture Maps dataset for a given release and theme/type pairs
    in a concurrent manner and returns a list of GeoDataFrames as a result.

    Order of GeoDataFrames is the same as the input theme_type_pairs list.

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
        list[gpd.GeoDataFrame]: List of GeoDataFrames with Overture Maps features.
    """
    parsed_geoparquet_files = download_data_for_multiple_types(
        theme_type_pairs=theme_type_pairs,
        geometry_filter=geometry_filter,
        release=release,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )
    return [
        geodataframe_from_parquet(parsed_geoparquet_file)
        for parsed_geoparquet_file in parsed_geoparquet_files
    ]


@overload
def convert_bounding_box_to_parquet(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


@overload
def convert_bounding_box_to_parquet(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


@overload
def convert_bounding_box_to_parquet(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path: ...


def convert_bounding_box_to_parquet(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> Path:
    """
    Get a GeoParquet file with Overture Maps data within given bounding box.

    Automatically downloads Overture Maps dataset for a given release and theme/type
    in a concurrent manner and returns a single file as a result.

    Args:
        theme (str): Theme of the dataset.
        type (str): Type of the dataset.
        bbox (tuple[float, float, float, float]): Bounding box used to filter data.
            Order of values: xmin, ymin, xmax, ymax.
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
        Path: Path to the generated GeoParquet file.

    Examples:
        Get buildings in the center of London.

        >>> import overturemaestro as om
        >>> london_bbox = (-0.120077, 51.498164, -0.090809, 51.508849)
        >>> gpq_path = om.convert_bounding_box_to_parquet(
        ...     theme="buildings",
        ...     type="building",
        ...     bbox=london_bbox,
        ... ) # doctest: +IGNORE_RESULT
        >>> gpq_path.as_posix() # doctest: +IGNORE_RESULT
        'files/2024-08-20.0/theme=buildings/type=building/7ed11f0d_nofilter_sorted.parquet'

        Inspect the content
        >>> import geopandas as gpd
        >>> gdf = gpd.read_parquet(gpq_path)
        >>> len(gdf) # doctest: +IGNORE_RESULT
        1863
        >>> list(gdf.columns) # doctest: +IGNORE_RESULT
        ['id', 'geometry', 'bbox', 'version', 'sources', 'subtype', 'class', 'names', 'level',
        'has_parts', 'height', 'is_underground', 'num_floors', 'num_floors_underground',
        'min_height', 'min_floor', 'facade_color', 'facade_material', 'roof_material', 'roof_shape',
        'roof_direction', 'roof_orientation', 'roof_color', 'roof_height', 'theme', 'type']

        Download museums in the same area from places dataset with a filter.

        >>> gpq_path = om.convert_bounding_box_to_parquet(
        ...     # release="2024-08-20.0", # you can pass release version explicitly
        ...     theme="places",
        ...     type="place",
        ...     bbox=london_bbox,
        ...     pyarrow_filter=[[
        ...         (("taxonomy", "primary"), "=", "museum"),
        ...         ("confidence", ">", 0.95),
        ...     ]],
        ... ) # doctest: +IGNORE_RESULT
        >>> gdf = gpd.read_parquet(gpq_path)
        >>> len(gdf) # doctest: +IGNORE_RESULT
        5
        >>> gdf[["id", "names", "confidence"]] # doctest: +IGNORE_RESULT
                                         id                               names  confidence
        0  08f194ad1499c8b1038ff3e213d81456  {'primary': 'Florence Nightinga...    0.982253
        1  08f194ad149044c6037575af3681766f  {'primary': 'Philip Simpson Des...    0.969941
        2  08f194ad32a0d494030fdddc1b405fb1  {'primary': 'Shakespeare's Glob...    0.991993
        3  08f194ad30695784036410e184708927  {'primary': 'Clink Street Londo...    0.965185
        4  08f194ad30690a42034312e00c0254a2  {'primary': 'The Clink Prison M...    0.982253
    """
    return convert_geometry_to_parquet(
        theme=theme,
        type=type,
        geometry_filter=box(*bbox),
        release=release,
        pyarrow_filter=pyarrow_filter,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        result_file_path=result_file_path,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )


@overload
def convert_bounding_box_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


@overload
def convert_bounding_box_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
    release: str,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


@overload
def convert_bounding_box_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]: ...


def convert_bounding_box_to_parquet_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[Path]:
    """
    Get GeoParquet files with Overture Maps data within given bounding box for multiple types.

    Automatically downloads Overture Maps dataset for a given release and theme/type pairs
    in a concurrent manner and returns a list of files as a result.

    Order of paths is the same as the input theme_type_pairs list.

    Args:
        theme_type_pairs (Optional[list[tuple[str, str]]]): Pairs of themes and types of
            the dataset. If None, taken from the hierarchy filter.
        bbox (tuple[float, float, float, float]): Bounding box used to filter data.
            Order of values: xmin, ymin, xmax, ymax.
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
        list[Path]: List of paths to the generated GeoParquet files.
    """
    return convert_geometry_to_parquet_for_multiple_types(
        theme_type_pairs=theme_type_pairs,
        geometry_filter=box(*bbox),
        release=release,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )


@overload
def convert_bounding_box_to_geodataframe(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame: ...


@overload
def convert_bounding_box_to_geodataframe(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
    release: str,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame: ...


@overload
def convert_bounding_box_to_geodataframe(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
    release: Optional[str] = None,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame: ...


def convert_bounding_box_to_geodataframe(
    theme: str,
    type: str,
    bbox: tuple[float, float, float, float],
    release: Optional[str] = None,
    *,
    pyarrow_filter: Optional[PYARROW_FILTER] = None,
    hierarchy_filter: Optional[HierarchyFilterValue] = None,
    columns_to_download: Optional[list[str]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> gpd.GeoDataFrame:
    """
    Get a GeoDataFrame with Overture Maps data within given bounding box.

    Automatically downloads Overture Maps dataset for a given release and theme/type
    in a concurrent manner and returns a single GeoDataFrame as a result.

    Args:
        theme (str): Theme of the dataset.
        type (str): Type of the dataset.
        bbox (tuple[float, float, float, float]): Bounding box used to filter data.
            Order of values: xmin, ymin, xmax, ymax.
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
        gpd.GeoDataFrame: GeoDataFrame with Overture Maps features.

    Examples:
        Get buildings in the center of London.

        >>> import overturemaestro as om
        >>> london_bbox = (-0.120077, 51.498164, -0.090809, 51.508849)
        >>> gdf = om.convert_bounding_box_to_geodataframe(
        ...     theme="buildings",
        ...     type="building",
        ...     bbox=london_bbox,
        ... ) # doctest: +IGNORE_RESULT
        >>> gdf[['names', 'subtype']].sort_index() # doctest: +IGNORE_RESULT
                                                                       names       subtype
        id
        08b194ad14804fff0200fea269f9879c  {'primary': 'Park Plaza London ...          None
        08b194ad14812fff02006b5f7b4749e1                                None          None
        08b194ad14814fff02002e44dac80f43  {'primary': 'The Barn', 'common...  agricultural
        08b194ad14814fff0200c77856a66cd7                                None          None
        08b194ad14814fff0200dbc14b9a6d57                                None          None
        ...                                                              ...           ...
        08b194ad33db2fff02006a3ce00700f9  {'primary': 'citizenM hotel Lon...          None
        08b194ad33db3fff02008b05d22745ed  {'primary': 'Metal Box Factory'...          None
        08b194ad33db4fff0200cb2043a25c3c                                None    commercial
        08b194ad33db4fff0200f2ead15d53ac                                None   residential
        08b194ad33db5fff02005eaafd2ff033  {'primary': 'Cooper & Southwark...    commercial
        <BLANKLINE>
        [1863 rows x 2 columns]

        Download museums in the same area from places dataset with a filter.

        >>> gdf = om.convert_bounding_box_to_geodataframe(
        ...     # release="2024-08-20.0", # you can pass release version explicitly
        ...     theme="places",
        ...     type="place",
        ...     bbox=london_bbox,
        ...     pyarrow_filter=[[
        ...         (("taxonomy", "primary"), "=", "museum"),
        ...         ("confidence", ">", 0.95),
        ...     ]],
        ... ) # doctest: +IGNORE_RESULT
        >>> gdf[["names", "confidence"]].sort_values(
        ...     by='confidence', ascending=False
        ... ) # doctest: +IGNORE_RESULT
                                                                       names  confidence
        id
        08f194ad32a0d494030fdddc1b405fb1  {'primary': 'Shakespeare's Glob...    0.991993
        08f194ad1499c8b1038ff3e213d81456  {'primary': 'Florence Nightinga...    0.982253
        08f194ad30690a42034312e00c0254a2  {'primary': 'The Clink Prison M...    0.982253
        08f194ad149044c6037575af3681766f  {'primary': 'Philip Simpson Des...    0.969941
        08f194ad30695784036410e184708927  {'primary': 'Clink Street Londo...    0.965185
    """
    return convert_geometry_to_geodataframe(
        theme=theme,
        type=type,
        geometry_filter=box(*bbox),
        release=release,
        pyarrow_filter=pyarrow_filter,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )


@overload
def convert_bounding_box_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]: ...


@overload
def convert_bounding_box_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
    release: str,
    *,
    pyarrow_filters: Optional[PYARROW_FILTERS] = None,
    hierarchy_filter: Optional[Union[HierarchyFilter, GroupedHierarchyFilter]] = None,
    columns_to_download: Optional[list[Optional[list[str]]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]: ...


@overload
def convert_bounding_box_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]: ...


def convert_bounding_box_to_geodataframe_for_multiple_types(
    theme_type_pairs: Optional[list[tuple[str, str]]],
    bbox: tuple[float, float, float, float],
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
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> list[gpd.GeoDataFrame]:
    """
    Get GeoDataFrames list with Overture Maps data within given bounding box for multiple types.

    Automatically downloads Overture Maps dataset for a given release and theme/type pairs
    in a concurrent manner and returns a list of GeoDataFrames as a result.

    Order of GeoDataFrames is the same as the input theme_type_pairs list.

    Args:
        theme_type_pairs (Optional[list[tuple[str, str]]]): Pairs of themes and types of
            the dataset. If None, taken from the hierarchy filter.
        bbox (tuple[float, float, float, float]): Bounding box used to filter data.
            Order of values: xmin, ymin, xmax, ymax.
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
        list[gpd.GeoDataFrame]: List of GeoDataFrames with Overture Maps features.
    """
    return convert_geometry_to_geodataframe_for_multiple_types(
        theme_type_pairs=theme_type_pairs,
        geometry_filter=box(*bbox),
        release=release,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=columns_to_download,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )


def convert_geometry_to_parquet_for_hierarchy_filter(
    hierarchy_filter: Union[HierarchyFilter, GroupedHierarchyFilter],
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    pyarrow_filters: Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> dict[tuple[str, str], Path]:
    """
    Get GeoParquet files with Overture Maps data within given geometry for a hierarchy filter.

    Datasets to download are taken from the filter, so theme/type pairs aren't needed. Returns
    a dictionary with GeoParquet files per theme type pair, in the order from the filter.

    Args:
        hierarchy_filter (Union[HierarchyFilter, GroupedHierarchyFilter]): Names from the data
            hierarchy starting from the theme used to select and filter features, e.g.
            `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`. `False` cuts off a
            name with everything below it. Levels can't be skipped, except for places categories,
            which are passed without nesting, as names from any taxonomy level and match the primary
            category with all its descendants. Named groups are merged together.
        geometry_filter (BaseGeometry): Geometry used to filter data.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        pyarrow_filters (Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]], optional):
            Dictionary with pyarrow expressions used to additionally filter specific theme type
            pairs, e.g.
            `{("places", "place"): [("confidence", ">", 0.9)]}`. Pairs missing in the dictionary
            are filtered only with the hierarchy filter. Defaults to None.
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
        dict[tuple[str, str], Path]: Paths to the generated GeoParquet files per theme type pair.
    """
    if not release:
        release = get_newest_release_version()

    theme_type_pairs = list(resolve_hierarchy_filter(hierarchy_filter, release=release))
    parsed_geoparquet_files = download_data_for_multiple_types(
        theme_type_pairs=theme_type_pairs,
        geometry_filter=geometry_filter,
        release=release,
        pyarrow_filters=pyarrow_filters,
        hierarchy_filter=hierarchy_filter,
        columns_to_download=None,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )
    return dict(zip(theme_type_pairs, parsed_geoparquet_files))


def convert_geometry_to_geodataframe_for_hierarchy_filter(
    hierarchy_filter: Union[HierarchyFilter, GroupedHierarchyFilter],
    geometry_filter: BaseGeometry,
    release: Optional[str] = None,
    *,
    pyarrow_filters: Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> dict[tuple[str, str], gpd.GeoDataFrame]:
    """
    Get GeoDataFrames with Overture Maps data within given geometry for a hierarchy filter.

    Datasets to download are taken from the filter, so theme/type pairs aren't needed. Returns
    a dictionary with GeoDataFrames per theme type pair, in the order from the filter.

    Args:
        hierarchy_filter (Union[HierarchyFilter, GroupedHierarchyFilter]): Names from the data
            hierarchy starting from the theme used to select and filter features, e.g.
            `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`. `False` cuts off a
            name with everything below it. Levels can't be skipped, except for places categories,
            which are passed without nesting, as names from any taxonomy level and match the primary
            category with all its descendants. Named groups are merged together.
        geometry_filter (BaseGeometry): Geometry used to filter data.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        pyarrow_filters (Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]], optional):
            Dictionary with pyarrow expressions used to additionally filter specific theme type
            pairs, e.g.
            `{("places", "place"): [("confidence", ">", 0.9)]}`. Pairs missing in the dictionary
            are filtered only with the hierarchy filter. Defaults to None.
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
        dict[tuple[str, str], gpd.GeoDataFrame]: GeoDataFrames with Overture Maps features per theme
            type pair.
    """
    parsed_geoparquet_files = convert_geometry_to_parquet_for_hierarchy_filter(
        hierarchy_filter=hierarchy_filter,
        geometry_filter=geometry_filter,
        release=release,
        pyarrow_filters=pyarrow_filters,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )
    return {
        theme_type_pair: geodataframe_from_parquet(parsed_geoparquet_file)
        for theme_type_pair, parsed_geoparquet_file in parsed_geoparquet_files.items()
    }


def convert_bounding_box_to_parquet_for_hierarchy_filter(
    hierarchy_filter: Union[HierarchyFilter, GroupedHierarchyFilter],
    bbox: tuple[float, float, float, float],
    release: Optional[str] = None,
    *,
    pyarrow_filters: Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> dict[tuple[str, str], Path]:
    """
    Get GeoParquet files with Overture Maps data within given bounding box for a hierarchy filter.

    Datasets to download are taken from the filter, so theme/type pairs aren't needed. Returns
    a dictionary with GeoParquet files per theme type pair, in the order from the filter.

    Args:
        hierarchy_filter (Union[HierarchyFilter, GroupedHierarchyFilter]): Names from the data
            hierarchy starting from the theme used to select and filter features, e.g.
            `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`. `False` cuts off a
            name with everything below it. Levels can't be skipped, except for places categories,
            which are passed without nesting, as names from any taxonomy level and match the primary
            category with all its descendants. Named groups are merged together.
        bbox (tuple[float, float, float, float]): Bounding box used to filter data.
            Order of values: xmin, ymin, xmax, ymax.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        pyarrow_filters (Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]], optional):
            Dictionary with pyarrow expressions used to additionally filter specific theme type
            pairs, e.g.
            `{("places", "place"): [("confidence", ">", 0.9)]}`. Pairs missing in the dictionary
            are filtered only with the hierarchy filter. Defaults to None.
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
        dict[tuple[str, str], Path]: Paths to the generated GeoParquet files per theme type pair.
    """
    return convert_geometry_to_parquet_for_hierarchy_filter(
        hierarchy_filter=hierarchy_filter,
        geometry_filter=box(*bbox),
        release=release,
        pyarrow_filters=pyarrow_filters,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )


def convert_bounding_box_to_geodataframe_for_hierarchy_filter(
    hierarchy_filter: Union[HierarchyFilter, GroupedHierarchyFilter],
    bbox: tuple[float, float, float, float],
    release: Optional[str] = None,
    *,
    pyarrow_filters: Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]] = None,
    compression: str = PARQUET_COMPRESSION,
    compression_level: int = PARQUET_COMPRESSION_LEVEL,
    row_group_size: int = PARQUET_ROW_GROUP_SIZE,
    ignore_cache: bool = False,
    working_directory: Union[str, Path] = "files",
    verbosity_mode: VERBOSITY_MODE = "transient",
    max_workers: Optional[int] = None,
    sort_result: bool = True,
) -> dict[tuple[str, str], gpd.GeoDataFrame]:
    """
    Get GeoDataFrames with Overture Maps data within given bounding box for a hierarchy filter.

    Datasets to download are taken from the filter, so theme/type pairs aren't needed. Returns
    a dictionary with GeoDataFrames per theme type pair, in the order from the filter.

    Args:
        hierarchy_filter (Union[HierarchyFilter, GroupedHierarchyFilter]): Names from the data
            hierarchy starting from the theme used to select and filter features, e.g.
            `{"base": {"water": True}, "places": {"place": ["food_and_drink"]}}`. `False` cuts off a
            name with everything below it. Levels can't be skipped, except for places categories,
            which are passed without nesting, as names from any taxonomy level and match the primary
            category with all its descendants. Named groups are merged together.
        bbox (tuple[float, float, float, float]): Bounding box used to filter data.
            Order of values: xmin, ymin, xmax, ymax.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        pyarrow_filters (Optional[Mapping[tuple[str, str], Optional[PYARROW_FILTER]]], optional):
            Dictionary with pyarrow expressions used to additionally filter specific theme type
            pairs, e.g.
            `{("places", "place"): [("confidence", ">", 0.9)]}`. Pairs missing in the dictionary
            are filtered only with the hierarchy filter. Defaults to None.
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
        dict[tuple[str, str], gpd.GeoDataFrame]: GeoDataFrames with Overture Maps features per theme
            type pair.
    """
    return convert_geometry_to_geodataframe_for_hierarchy_filter(
        hierarchy_filter=hierarchy_filter,
        geometry_filter=box(*bbox),
        release=release,
        pyarrow_filters=pyarrow_filters,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        verbosity_mode=verbosity_mode,
        max_workers=max_workers,
        sort_result=sort_result,
    )
