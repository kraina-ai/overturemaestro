"""
Hierarchy index.

Index of all names existing in the hierarchy of a given release, with a single file per type. Used
by the hierarchy filter to validate names and by the wide form to define columns.

Directories with the index have the wide form in their names, because it was originally created only
for its types. They are kept, so older versions of the library can use the same files.
"""

import json
from pathlib import Path
from typing import Optional, Union, overload

import numpy as np
import pandas as pd
import pyarrow.fs as fs
from fsspec.implementations.http import HTTPFileSystem
from pooch import file_hash, retrieve
from pooch import get_logger as get_pooch_logger
from requests import HTTPError
from rich import print as rprint
from rq_geo_toolkit.duckdb import temporary_duckdb_connection
from rq_geo_toolkit.file_utils import atomic_output_path

from overturemaestro._rich_progress import VERBOSITY_MODE, progress_display
from overturemaestro.cache import (
    _get_global_wide_form_release_cache_directory,
    _get_local_wide_form_release_cache_directory,
)
from overturemaestro.release_index import (
    LFS_DIRECTORY_URL,
    _check_release_version,
    get_newest_release_version,
)

DATASET_PATH = "overturemaps-us-west-2/release"

HIERARCHY_COLUMNS = ("subtype", "class", "subclass")
"""
Columns with consecutive levels of the hierarchy.

Datasets can have only some of them. Places are an exception, with levels from the taxonomy.
"""

PLACES_CATEGORY_COLUMN = "category"


@overload
def load_hierarchy_release_index(
    theme: str,
    type: str,
    *,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> pd.DataFrame: ...


@overload
def load_hierarchy_release_index(
    theme: str,
    type: str,
    release: str,
    *,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> pd.DataFrame: ...


@overload
def load_hierarchy_release_index(
    theme: str,
    type: str,
    release: Optional[str] = None,
    *,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> pd.DataFrame: ...


def load_hierarchy_release_index(
    theme: str,
    type: str,
    release: Optional[str] = None,
    *,
    remote_index: bool = False,
    skip_index_download: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> pd.DataFrame:
    """
    Load hierarchy index with all existing combinations of names for a single type.

    Args:
        theme (str): Theme of the dataset.
        type (str): Type of the dataset.
        release (Optional[str], optional): Release version. If not provided, will automatically load
            newest available release version. Defaults to None.
        remote_index (bool, optional): Avoid downloading the index and stream it from remote source.
            Defaults to False.
        skip_index_download (bool, optional): Avoid downloading the index if doesn't exist locally
            and generate it instead. Defaults to False.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        pd.DataFrame: Table with a column per hierarchy level and a row per existing combination of
            names. Places have an additional column with a category name. Types without a hierarchy
            have an empty table without columns.
    """
    if not release:
        release = get_newest_release_version()

    _check_release_version(release)
    cache_directory = _get_global_wide_form_release_cache_directory(release)
    index_file_path: Union[Path, str] = cache_directory / _get_hierarchy_release_index_file_name(
        theme, type
    )

    file_exists = Path(index_file_path).exists()
    filesystem = None

    if not file_exists:
        if remote_index:
            filesystem = HTTPFileSystem()
            local_cache_path = _get_local_wide_form_release_cache_directory(release)
            index_file_path = LFS_DIRECTORY_URL + str(
                local_cache_path / _get_hierarchy_release_index_file_name(theme, type)
            )
        elif skip_index_download:
            # Generate the index and skip download
            generate_hierarchy_release_index(
                release,
                verbosity_mode=verbosity_mode,
            )
        else:
            # Try to download the index or generate it if cannot be downloaded
            _ = download_existing_hierarchy_release_index(
                release,
                verbosity_mode=verbosity_mode,
            ) or generate_hierarchy_release_index(
                release,
                verbosity_mode=verbosity_mode,
            )

        if not remote_index and not Path(index_file_path).exists():
            # indexes published before adding all types to them don't have the missing ones
            _generate_index_file(theme, type, release, Path(index_file_path))

    return pd.read_parquet(index_file_path, filesystem=filesystem)


@overload
def download_existing_hierarchy_release_index(
    *,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool: ...


@overload
def download_existing_hierarchy_release_index(
    release: str, *, verbosity_mode: VERBOSITY_MODE = "transient"
) -> bool: ...


def download_existing_hierarchy_release_index(
    release: Optional[str] = None,
    *,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool:
    """
    Download a pregenerated hierarchy index for an Overture Maps dataset release.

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
    return _download_existing_hierarchy_release_index(
        release=release, verbosity_mode=verbosity_mode
    )


def _download_existing_hierarchy_release_index(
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
    if (theme is None and type is not None) or (theme is not None and type is None):
        raise ValueError("Theme and type both have to be present or None.")

    if not release:
        release = get_newest_release_version()

    _check_release_version(release)

    global_cache_directory = _get_global_wide_form_release_cache_directory(release)
    local_cache_directory = _get_local_wide_form_release_cache_directory(release)

    logger = get_pooch_logger()
    logger.setLevel("WARNING")

    try:
        index_content_file_name = "release_index_content.json"
        index_content_file_url = (
            LFS_DIRECTORY_URL + (local_cache_directory / index_content_file_name).as_posix()
        )
        retrieve(
            index_content_file_url,
            fname=index_content_file_name,
            path=global_cache_directory,
            progressbar=False,
            known_hash=None,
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
                file_name = _get_hierarchy_release_index_file_name(theme_value, type_value)

                if theme_value == theme and type_value == type:
                    continue

                index_file_url = LFS_DIRECTORY_URL + (local_cache_directory / file_name).as_posix()
                retrieve(
                    index_file_url,
                    fname=file_name,
                    path=global_cache_directory,
                    progressbar=False,
                    known_hash=sha_value,
                )

    except HTTPError as ex:
        if ex.response.status_code == 404:
            return False

        raise

    return True


def generate_hierarchy_release_index(
    release: str,
    ignore_cache: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool:
    """
    Generate a hierarchy index for an Overture Maps dataset release.

    Args:
        release (str): Release version.
        ignore_cache (bool, optional): Whether to ignore precalculated parquet files or not.
            Defaults to False.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        bool: Information whether index have been generated or not.
    """
    return _generate_hierarchy_release_index(
        release=release, ignore_cache=ignore_cache, verbosity_mode=verbosity_mode
    )


def _generate_hierarchy_release_index(
    release: str,
    index_location_path: Optional[Path] = None,
    ignore_cache: bool = False,
    verbosity_mode: VERBOSITY_MODE = "transient",
) -> bool:
    """
    Generate files with all existing hierarchy names for an Overture Maps dataset release.

    Args:
        release (str): Release version.
        index_location_path (Path, optional): Specify index location path. If not, will generate to
            the global cache location. Defaults to None.
        ignore_cache (bool, optional): Whether to ignore precalculated parquet files or not.
            Defaults to False.
        verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
            verbosity mode. Can be one of: silent, transient and verbose. Silent disables
            output completely. Transient tracks progress, but removes output after finished.
            Verbose leaves all progress outputs in the stdout. Defaults to "transient".

    Returns:
        bool: Information whether index have been generated or not.
    """
    _check_release_version(release)
    cache_directory = Path(
        index_location_path or _get_global_wide_form_release_cache_directory(release)
    )
    release_index_path = cache_directory / "release_index_content.json"

    if release_index_path.exists() and not ignore_cache:
        rprint("Cache exists. Skipping generation.")
        return False

    cache_directory.mkdir(exist_ok=True, parents=True)

    file_hashes = []

    with progress_display(verbosity_mode) as display, display.bar("Saving parquet indexes") as task:
        for theme_value, type_value in task.track(_list_theme_type_pairs(release)):
            file_name = _get_hierarchy_release_index_file_name(theme_value, type_value)
            cache_file_path = cache_directory / file_name

            if cache_file_path.exists() and not ignore_cache:
                rprint(f"Cache for {theme_value}/{type_value} exists. Skipping generation.")
                file_hashes.append(
                    dict(theme=theme_value, type=type_value, sha=file_hash(str(cache_file_path)))
                )
                continue

            _generate_index_file(theme_value, type_value, release, cache_file_path)
            file_hashes.append(
                dict(theme=theme_value, type=type_value, sha=file_hash(str(cache_file_path)))
            )
            rprint(f"Saved index file {cache_file_path}")

    pd.DataFrame(file_hashes).to_json(release_index_path, orient="records")

    return True


def _get_hierarchy_release_index_file_name(theme_value: str, type_value: str) -> str:
    return f"{theme_value}_{type_value}.parquet"


def _list_theme_type_pairs(release: str) -> list[tuple[str, str]]:
    filesystem = fs.S3FileSystem(anonymous=True, region="us-west-2")
    return sorted(
        (theme.base_name.removeprefix("theme="), type_.base_name.removeprefix("type="))
        for theme in filesystem.get_file_info(fs.FileSelector(f"{DATASET_PATH}/{release}"))
        if theme.base_name.startswith("theme=")
        for type_ in filesystem.get_file_info(fs.FileSelector(theme.path))
        if type_.base_name.startswith("type=")
    )


def _generate_index_file(theme: str, type: str, release: str, index_file_path: Path) -> None:
    df = (
        _read_places_hierarchy(release)
        if (theme, type) == ("places", "place")
        else _read_hierarchy(theme, type, release)
    )
    index_file_path.parent.mkdir(exist_ok=True, parents=True)
    with atomic_output_path(index_file_path) as temporary_path:
        df.to_parquet(temporary_path)


def _read_hierarchy(theme: str, type: str, release: str) -> pd.DataFrame:
    """Detect hierarchy columns of the dataset and read all combinations of their values."""
    with temporary_duckdb_connection() as connection:
        for extension in ("spatial", "httpfs"):
            connection.install_extension(extension)
            connection.load_extension(extension)

        dataset_path = f"s3://{DATASET_PATH}/{release}/theme={theme}/type={type}/*"
        dataset = connection.sql(
            f"SELECT * FROM read_parquet('{dataset_path}', hive_partitioning=false)"
        )
        hierarchy_columns = [c for c in HIERARCHY_COLUMNS if c in dataset.columns]
        if not hierarchy_columns:
            return pd.DataFrame()

        return dataset.select(*hierarchy_columns).distinct().order("ALL").to_df()


def _read_places_hierarchy(release: str) -> pd.DataFrame:
    """Read all categories of places with their paths in the taxonomy."""
    # importing from advanced functions on the top level would be circular
    from overturemaestro.advanced_functions.poi import _download_taxonomy_for_release

    with temporary_duckdb_connection() as connection:
        for extension in ("spatial", "httpfs"):
            connection.install_extension(extension)
            connection.load_extension(extension)

        dataset_path = f"s3://{DATASET_PATH}/{release}/theme=places/type=place/*"

        df = (
            connection.sql(
                f"""
            SELECT DISTINCT
                taxonomy.primary as column_name
            FROM read_parquet(
                '{dataset_path}',
                hive_partitioning=false
            )
            UNION
            SELECT DISTINCT
                UNNEST(taxonomy.alternates) as column_name
            FROM read_parquet(
                '{dataset_path}',
                hive_partitioning=false
            )
            """
            )
            .to_df()
            .dropna()
            .sort_values(by="column_name")
            .reset_index(drop=True)
        )

    hierarchy_data = _download_taxonomy_for_release(release)

    hierarchy_split = hierarchy_data["taxonomy"].str.split(" > ", expand=True)
    hierarchy_split.columns = [str(i + 1) for i in range(hierarchy_split.shape[1])]

    primary_df = hierarchy_data[["primary"]].rename(columns={"primary": "category"})
    data_split = pd.concat([primary_df, hierarchy_split], axis=1)

    rows = data_split.to_dict(orient="records")

    for category_name in df["column_name"]:
        if category_name not in data_split["category"].values:
            rows.append({"category": category_name, "1": category_name})

    return pd.DataFrame(rows).replace({np.nan: None})
