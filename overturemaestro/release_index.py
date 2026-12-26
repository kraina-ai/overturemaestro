"""
Release index cache utilities.

Functions used to load cached release index, download it from a dedicated repository or to generate
it on demand.
"""

import json
import tempfile
import warnings
from datetime import date
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Optional, Union, cast, overload
from urllib.parse import urlparse

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.fs as fs
import requests
from aiohttp import ClientError, ClientResponseError
from fsspec.implementations.http import HTTPFileSystem
from pooch import file_hash, retrieve
from pooch import get_logger as get_pooch_logger
from requests import RequestException
from rich import print as rprint
from rq_geo_toolkit.geoparquet_sorting import sort_geoparquet_file_by_geometry
from shapely import box
from shapely.geometry.base import BaseGeometry
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential, wait_random

from overturemaestro._constants import GEOMETRY_COLUMN, PARQUET_COMPRESSION, PARQUET_ROW_GROUP_SIZE
from overturemaestro._rich_progress import VERBOSITY_MODE, progress_display
from overturemaestro.cache import (
    _get_global_release_cache_directory,
    _get_local_release_cache_directory,
    get_global_release_cache_directory,
)

__all__ = [
    "download_existing_release_index",
    "generate_release_index",
    "get_available_theme_type_pairs",
    "get_global_release_cache_directory",
    "get_newest_release_version",
    "load_release_index",
    "load_release_indexes",
]

# This is the release with bbox with proper naming convention
MINIMAL_SUPPORTED_RELEASE_VERSION = "2024-04-16-beta.0"

# Dedicated GitHub repository with precalculated indexes
LFS_DIRECTORY_URL = (
    "https://raw.githubusercontent.com/kraina-ai/overturemaps-releases-indexes/main/"
)

STAC_CATALOG_URL = "https://stac.overturemaps.org/catalog.json"


class ReleaseVersionNotSupportedError(ValueError): ...  # noqa: D101


def _is_temporary_error(ex: BaseException) -> bool:
    """Check if a failed request can succeed later: rate limits, server and connection errors."""
    status_code: Optional[int] = None
    if isinstance(ex, RequestException) and ex.response is not None:
        status_code = ex.response.status_code
    elif isinstance(ex, ClientResponseError):  # raised by fsspec
        status_code = ex.status

    if status_code is not None:
        return status_code == 429 or status_code >= 500

    return isinstance(ex, (RequestException, ClientError, TimeoutError))


# Waits around 30 seconds in total
_retry_temporary_errors = retry(
    retry=retry_if_exception(_is_temporary_error),
    wait=wait_exponential(max=16) + wait_random(0, 1),
    stop=stop_after_attempt(6),
    reraise=True,
)


def get_newest_release_version() -> str:
    """
    Get newest available OvertureMaps release version.

    Checks available precalculated release indexes in the GitHub repository
    and returns the newest available version.

    Returns:
        str: Release version.
    """
    release_versions = _load_all_available_release_versions_from_stac()
    return max(release_versions)


def get_available_release_versions() -> list[str]:
    """
    Get available OvertureMaps release versions.

    Checks available precalculated release indexes in the GitHub repository
    and returns them.

    Returns:
        list[str]: Release versions.
    """
    return sorted(_load_all_available_release_versions_from_stac())[::-1]


@overload
def load_release_indexes(
    theme_type_pairs: list[tuple[str, str]],
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame: ...


@overload
def load_release_indexes(
    theme_type_pairs: list[tuple[str, str]],
    release: str,
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame: ...


@overload
def load_release_indexes(
    theme_type_pairs: list[tuple[str, str]],
    release: Optional[str] = None,
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame: ...


def load_release_indexes(
    theme_type_pairs: list[tuple[str, str]],
    release: Optional[str] = None,
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame:
    """
    Load multiple release indexes as a GeoDataFrame.

    Args:
        theme_type_pairs (list[tuple[str, str]]): Pairs of themes and types of the dataset.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        geometry_filter (Optional[BaseGeometry], optional): Geometry to pre-filter resulting rows.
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
        gpd.GeoDataFrame: Index with bounding boxes for each row group for each parquet file.
    """
    return gpd.pd.concat(
        load_release_index(
            theme=theme_value,
            type=type_value,
            release=release,
            geometry_filter=geometry_filter,
            remote_index=remote_index,
            skip_index_download=skip_index_download,
            verbosity_mode=verbosity_mode,
        )
        for theme_value, type_value in theme_type_pairs
    )


@overload
def load_release_index(
    theme: str,
    type: str,
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame: ...


@overload
def load_release_index(
    theme: str,
    type: str,
    release: str,
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame: ...


@overload
def load_release_index(
    theme: str,
    type: str,
    release: Optional[str] = None,
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame: ...


def load_release_index(
    theme: str,
    type: str,
    release: Optional[str] = None,
    *,
    geometry_filter: Optional[BaseGeometry] = None,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> gpd.GeoDataFrame:
    """
    Load release index as a GeoDataFrame.

    Args:
        theme (str): Theme of the dataset.
        type (str): Type of the dataset.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        geometry_filter (Optional[BaseGeometry], optional): Geometry to pre-filter resulting rows.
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
        gpd.GeoDataFrame: Index with bounding boxes for each row group for each parquet file.
    """
    if not release:
        release = get_newest_release_version()

    _check_release_version(release)
    cache_directory = _get_global_release_cache_directory(release)
    index_file_path = cache_directory / _get_index_file_name(theme, type)
    index_file: Union[Path, BytesIO] = index_file_path

    if not index_file_path.exists():
        if remote_index:
            index_file = _read_remote_index_file(
                _get_local_release_cache_directory(release) / _get_index_file_name(theme, type)
            )
        elif skip_index_download:
            # Generate the index and skip download
            generate_release_index(
                release,
                verbosity_mode=verbosity_mode,
            )
        else:
            # Try to download the index or generate it if cannot be downloaded
            _ = download_existing_release_index(
                release,
                verbosity_mode=verbosity_mode,
            ) or generate_release_index(
                release,
                verbosity_mode=verbosity_mode,
            )

    if geometry_filter is None:
        return gpd.read_parquet(path=index_file)

    xmin, ymin, xmax, ymax = geometry_filter.bounds

    df = gpd.read_parquet(path=index_file, bbox=(xmin, ymin, xmax, ymax))
    df = df[df.intersects(geometry_filter)]
    return df


@overload
def get_available_theme_type_pairs(
    *,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> list[tuple[str, str]]: ...


@overload
def get_available_theme_type_pairs(
    release: str,
    *,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> list[tuple[str, str]]: ...


def get_available_theme_type_pairs(
    release: Optional[str] = None,
    *,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> list[tuple[str, str]]:
    """
    Get a list of available theme and type objects for a given release.

    If the release index content is not present in the local cache, it is either downloaded from
    the dedicated repository or, if it is not available there, generated on demand.

    Args:
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        skip_index_download (bool, optional): Avoid downloading the index content if doesn't exist
            locally and generate it instead. Defaults to False.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        list[tuple[str, str]]: List of theme and type pairs.
    """
    if not release:
        release = get_newest_release_version()

    _check_release_version(release)

    cache_directory = _get_global_release_cache_directory(release)
    release_index_path = cache_directory / "release_index_content.json"

    if not release_index_path.exists():
        if not skip_index_download:
            # Try to download the index content or generate it if it cannot be downloaded
            _ = download_existing_release_index(
                release,
                verbosity_mode=verbosity_mode,
            ) or generate_release_index(
                release,
                verbosity_mode=verbosity_mode,
            )
        else:
            # Generate the index and skip download
            generate_release_index(
                release,
                verbosity_mode=verbosity_mode,
            )

        if not release_index_path.exists():
            raise FileNotFoundError(
                f"Release index content for release {release} is not available and could not be"
                " downloaded or generated."
            )

    index_content = pd.read_json(release_index_path)

    return sorted(index_content[["theme", "type"]].itertuples(index=False, name=None))


@overload
def download_existing_release_index(
    *,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool: ...


@overload
def download_existing_release_index(
    release: str, *, verbosity_mode: VERBOSITY_MODE = "transient"
) -> bool: ...


def download_existing_release_index(
    release: Optional[str] = None,
    *,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool:
    """
    Download a pregenerated index for an Overture Maps dataset release.

    Args:
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        bool: Information whether index have been downloaded or not.
    """
    return _download_existing_release_index(release=release, verbosity_mode=verbosity_mode)


def _download_existing_release_index(
    release: Optional[str] = None,
    theme: Optional[str] = None,
    type: Optional[str] = None,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool:
    """
    Download a pregenerated index for an Overture Maps dataset release.

    Args:
        theme (Optional[str], optional): Specify a theme to be downloaded. Defaults to None.
        type (Optional[str], optional): Specify a type to be downloaded. Defaults to None.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        bool: Information whether index have been downloaded or not.
    """
    if not release:
        release = get_newest_release_version()

    _check_release_version(release)
    if (theme is None and type is not None) or (theme is not None and type is None):
        raise ValueError("Theme and type both have to be present or None.")

    global_cache_directory = _get_global_release_cache_directory(release)
    local_cache_directory = _get_local_release_cache_directory(release)

    logger = get_pooch_logger()
    logger.setLevel("WARNING")

    try:
        index_content_file_name = "release_index_content.json"
        _download_index_file(
            local_cache_directory / index_content_file_name, global_cache_directory
        )

        theme_type_tuples = json.loads(
            (global_cache_directory / index_content_file_name).read_text()
        )

        with (
            progress_display(verbosity_mode) as display,
            display.bar("Downloading release indexes") as task,
        ):
            for theme_type_tuple in task.track(theme_type_tuples):
                theme_value = theme_type_tuple["theme"]
                type_value = theme_type_tuple["type"]
                sha_value = theme_type_tuple["sha"]
                file_name = _get_index_file_name(theme_value, type_value)

                if theme_value == theme and type_value == type:
                    continue

                _download_index_file(
                    local_cache_directory / file_name, global_cache_directory, sha_value
                )

    except RequestException as ex:
        _warn_about_download_error(ex)
        return False

    return True


@_retry_temporary_errors
def _download_index_file(
    repository_path: Path, directory: Path, known_hash: Optional[str] = None
) -> None:
    retrieve(
        LFS_DIRECTORY_URL + repository_path.as_posix(),
        fname=repository_path.name,
        path=directory,
        progressbar=False,
        known_hash=known_hash,
    )


@_retry_temporary_errors
def _read_remote_index_file(repository_path: Path) -> BytesIO:
    # Reading parquet directly with fsspec hides all HTTP errors behind FileNotFoundError
    return BytesIO(HTTPFileSystem().cat_file(LFS_DIRECTORY_URL + repository_path.as_posix()))


def _warn_about_download_error(ex: RequestException) -> None:
    # Missing index is expected for releases without a precalculated one
    if ex.response is None or ex.response.status_code != 404:
        warnings.warn(f"Cannot download the precalculated index: {ex}", stacklevel=2)


def generate_release_index(
    release: str,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool:
    """
    Generate an index for an Overture Maps dataset release.

    Args:
        release (str): Release version.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        bool: Information whether index have been generated or not.
    """
    return _generate_release_index(release=release, verbosity_mode=verbosity_mode)


def _generate_release_index(
    release: str,
    theme: Optional[str] = None,
    type: Optional[str] = None,
    dataset_path: str = "overturemaps-us-west-2/release",
    dataset_fs: Literal["local", "s3"] = "s3",
    index_location_path: Optional[Path] = None,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool:
    """
    Generate an index for an Overture Maps dataset release.

    Args:
        release (str): Release version.
        theme (Optional[str], optional): Specify a theme to be generated. Defaults to None.
        type (Optional[str], optional): Specify a type to be generated. Defaults to None.
        dataset_path (str, optional): Specify dataset path.
            Defaults to "overturemaps-us-west-2/release/".
        dataset_fs (Literal["local", "s3"], optional): Which filesystem use in PyArrow operations.
            Defaults to "s3".
        index_location_path (Path, optional): Specify index location path. If not, will generate to
            the global cache location. Defaults to None.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        bool: Information whether index have been generated or not.
    """
    _check_release_version(release)
    if (theme is None and type is not None) or (theme is not None and type is None):
        raise ValueError("Theme and type both have to be present or None.")

    cache_directory = Path(index_location_path or _get_global_release_cache_directory(release))
    release_index_path = cache_directory / "release_index_content.json"
    if theme is not None and type is not None:
        release_index_path = cache_directory / f"release_index_content_{theme}_{type}.json"

    # Files can be missing if the download has been interrupted
    if release_index_path.exists() and all(
        (cache_directory / _get_index_file_name(index["theme"], index["type"])).exists()
        for index in json.loads(release_index_path.read_text())
    ):
        rprint("Cache exists. Skipping generation.")
        return False

    cache_directory.mkdir(exist_ok=True, parents=True)

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp_dir_name:
        tmp_dir_path = Path(tmp_dir_name)

        dataset_path = f"{dataset_path}/{release}"
        if theme is not None and type is not None:
            dataset_path += f"/theme={theme}/type={type}"

        from overturemaestro._generate_bbox_index import get_rects_parallel

        df = get_rects_parallel(
            dataset_path=dataset_path,
            filesystem=(
                fs.S3FileSystem(
                    anonymous=True, region="us-west-2", request_timeout=30, connect_timeout=10
                )
                if dataset_fs == "s3"
                else None
            ),
            verbosity_mode=verbosity_mode,
        )

        df["split_filename"] = df["filename"].str.split("/")
        df["theme"] = df["split_filename"].apply(
            lambda path_parts: next(filter(lambda x: "theme=" in x, path_parts)).split("=")[1]
        )
        df["type"] = df["split_filename"].apply(
            lambda path_parts: next(filter(lambda x: "type=" in x, path_parts)).split("=")[1]
        )
        df = gpd.GeoDataFrame(
            df,
            geometry=np.apply_along_axis(
                lambda row: box(*row), 1, df[["xmin", "ymin", "xmax", "ymax"]].to_numpy()
            ),
            crs=4326,
        )

        with (
            progress_display(verbosity_mode) as display,
            display.bar("Saving geoparquet indexes") as task,
        ):
            theme_type_tuples = df[["theme", "type"]].drop_duplicates().reset_index(drop=True)
            file_hashes = []
            for value_tuple in task.track(theme_type_tuples.to_dict(orient="records")):
                theme_value = value_tuple["theme"]
                type_value = value_tuple["type"]
                file_name = _get_index_file_name(theme_value, type_value)

                df_subset = df[
                    (df["theme"] == theme_value) & (df["type"] == type_value)
                ].sort_values(["filename", "row_group"])
                cache_file_path = cache_directory / file_name

                unsorted_path = tmp_dir_path / file_name
                df_subset[
                    [
                        "filename",
                        "row_group",
                        GEOMETRY_COLUMN,
                    ]
                ].to_parquet(
                    unsorted_path,
                    schema_version="1.1.0",
                    write_covering_bbox=True,
                    row_group_size=PARQUET_ROW_GROUP_SIZE,
                    compression=PARQUET_COMPRESSION,
                    index=False,
                )
                sort_geoparquet_file_by_geometry(
                    input_file_path=unsorted_path,
                    output_file_path=cache_file_path,
                    sort_extent=(-180, -90, 180, 90),
                    working_directory=tmp_dir_path,
                    verbosity_mode=verbosity_mode,
                    compression="zstd",
                    compression_level=22,
                    row_group_size=PARQUET_ROW_GROUP_SIZE,
                )
                file_hashes.append(file_hash(str(cache_file_path)))
                rprint(f"Saved index file {cache_file_path}")

        theme_type_tuples["sha"] = pd.Series(file_hashes)
        theme_type_tuples.to_json(release_index_path, orient="records")

    return True


def _check_release_version(release: str) -> None:
    if release < MINIMAL_SUPPORTED_RELEASE_VERSION:
        raise ReleaseVersionNotSupportedError(
            f"Release version {release} is not supported."
            f" Minimal supported version is {MINIMAL_SUPPORTED_RELEASE_VERSION}."
        )


def _get_index_file_name(theme_value: str, type_value: str) -> str:
    return f"{theme_value}_{type_value}.parquet"


def _parse_release_versions_from_stac_catalog(stac_catalog: dict[str, Any]) -> list[str]:
    # Child links can be relative ("./2026-07-22.0/catalog.json") or absolute
    # ("https://stac.overturemaps.org/2026-08-19.0/catalog.json"), in both cases
    # the release version is the name of the directory containing catalog.json.
    return [
        PurePosixPath(urlparse(link["href"]).path).parent.name
        for link in stac_catalog["links"]
        if link["rel"] == "child"
    ]


@_retry_temporary_errors
def _download_stac_catalog() -> Any:
    response = requests.get(STAC_CATALOG_URL, allow_redirects=True)
    response.raise_for_status()
    return response.json()


def _load_all_available_release_versions_from_stac() -> list[str]:  # pragma: no cover
    release_versions_cache_file = (
        get_global_release_cache_directory() / "_available_release_versions.json"
    )

    current_date = date.today()
    if release_versions_cache_file.exists():
        cache_value = json.loads(release_versions_cache_file.read_text())
        cached_release_versions = cast("list[str]", cache_value["release_versions"])
        # Skip empty caches and ones written by older versions that parsed empty release names
        if (
            date.fromisoformat(cache_value["date"]) >= current_date
            and cached_release_versions
            and all(cached_release_versions)
        ):
            return cached_release_versions

    release_versions_cache_file.parent.mkdir(parents=True, exist_ok=True)
    logger = get_pooch_logger()
    logger.setLevel("WARNING")

    release_versions = _parse_release_versions_from_stac_catalog(_download_stac_catalog())
    if not release_versions or not all(release_versions):
        raise ValueError(
            "Cannot parse release versions from the STAC catalog."
            f" Parsed values: {release_versions}."
        )

    release_versions_cache_file.write_text(
        json.dumps(dict(date=current_date.isoformat(), release_versions=release_versions))
    )
    return release_versions


def _consolidate_release_index_files(
    release: str,
    remove_other_files: bool = False,
    index_location_path: Optional[Path] = None,
) -> bool:  # pragma: no cover
    _check_release_version(release)

    cache_directory = Path(index_location_path or _get_global_release_cache_directory(release))
    release_index_path = cache_directory / "release_index_content.json"
    if release_index_path.exists():
        rprint("Cache exists. Skipping generation.")
        return False

    index_content_json_files = list(cache_directory.glob("*.json"))

    all_indexes = [
        index_metadata
        for index_file in index_content_json_files
        for index_metadata in json.loads(index_file.read_text())
    ]

    release_index_path.write_text(json.dumps(all_indexes))

    if remove_other_files:
        for index_file in index_content_json_files:
            index_file.unlink()

    return True
