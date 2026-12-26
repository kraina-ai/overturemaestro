"""Tests related to using pregenerated release indexes."""

import io
from contextlib import nullcontext as does_not_raise
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import pandas as pd
import pytest
from aiohttp import ClientResponseError
from fsspec.implementations.http import HTTPFileSystem
from parametrization import Parametrization as P
from requests_mock import Mocker
from shapely import box
from shapely.geometry.base import BaseGeometry
from tenacity import wait_none

from overturemaestro import release_index
from overturemaestro.release_index import (
    LFS_DIRECTORY_URL,
    MINIMAL_SUPPORTED_RELEASE_VERSION,
    STAC_CATALOG_URL,
    ReleaseVersionNotSupportedError,
    _check_release_version,
    _parse_release_versions_from_stac_catalog,
    download_existing_release_index,
    generate_release_index,
    get_available_theme_type_pairs,
    get_newest_release_version,
    load_release_index,
    load_release_indexes,
)
from tests.conftest import TEST_RELEASE_VERSION


@pytest.mark.parametrize(
    "expectation,release_version",
    [
        (pytest.raises(ReleaseVersionNotSupportedError), "2024-03-12-alpha.0"),
        (does_not_raise(), MINIMAL_SUPPORTED_RELEASE_VERSION),
        (does_not_raise(), TEST_RELEASE_VERSION),
    ],
)  # type: ignore
def test_supported_release_version(expectation: Any, release_version: str) -> None:
    """Test if raises errors for unsupported release versions."""
    with expectation:
        _check_release_version(release_version)


def test_get_available_theme_type_pairs(test_release_version: str) -> None:
    """Test is loading available theme type pairs works."""
    pairs = get_available_theme_type_pairs(test_release_version)
    assert len(pairs) >= 14


@P.parameters("theme_type_pair", "geometry_filter")  # type: ignore
@P.case(
    "Base water - no filter",
    ("base", "water"),
    None,
)  # type: ignore
@P.case(
    "Buildings - bbox filter",
    ("buildings", "building"),
    box(-0.120077, 51.498164, -0.090809, 51.508849),
)  # type: ignore
def test_load_release_index(
    test_release_version: str,
    theme_type_pair: tuple[str, str],
    geometry_filter: Optional[BaseGeometry],
) -> None:
    """Test is load_release_index function works."""
    theme_value, type_value = theme_type_pair
    release_index = load_release_index(
        release=test_release_version,
        theme=theme_value,
        type=type_value,
        geometry_filter=geometry_filter,
    )
    assert len(release_index) > 0, "Empty result"
    assert (
        release_index["filename"]
        .str.startswith(
            f"overturemaps-us-west-2/release/{test_release_version}/theme={theme_value}/type={type_value}"
        )
        .all()
    ), "Some rows don't match expected filename structure"


def test_load_release_indexes(test_release_version: str) -> None:
    """Test is load_release_indexes function works."""
    theme_type_pairs = [("base", "water"), ("buildings", "building")]
    combined_release_index = load_release_indexes(
        release=test_release_version,
        theme_type_pairs=theme_type_pairs,
    )
    total_expected_length = sum(
        len(
            load_release_index(
                release=test_release_version,
                theme=theme_type_pair[0],
                type=theme_type_pair[1],
            )
        )
        for theme_type_pair in theme_type_pairs
    )
    assert len(combined_release_index) == total_expected_length


@pytest.mark.parametrize(
    "href,expected_release_version",
    [
        ("./2026-07-22.0/catalog.json", "2026-07-22.0"),
        ("https://stac.overturemaps.org/2026-08-19.0/catalog.json", "2026-08-19.0"),
        ("https://stac.overturemaps.org/2026-09-23.1/catalog.json", "2026-09-23.1"),
    ],
)  # type: ignore
def test_parse_release_versions_from_stac_catalog(href: str, expected_release_version: str) -> None:
    """Test if release versions are parsed from both relative and absolute STAC hrefs."""
    stac_catalog = {
        "links": [
            {"rel": "root", "href": "https://stac.overturemaps.org/catalog.json"},
            {"rel": "child", "href": href},
            {"rel": "self", "href": "https://stac.overturemaps.org/catalog.json"},
        ]
    }
    assert _parse_release_versions_from_stac_catalog(stac_catalog) == [expected_release_version]


INDEX_CONTENT_URL = f"{LFS_DIRECTORY_URL}release_indexes/{TEST_RELEASE_VERSION}/"


@pytest.fixture  # type: ignore
def empty_index_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Use an empty cache directory and don't wait between repeated requests."""
    monkeypatch.setattr(release_index, "_get_global_release_cache_directory", lambda _: tmp_path)
    monkeypatch.setattr(release_index, "get_global_release_cache_directory", lambda: tmp_path)
    for function in (
        release_index._download_index_file,
        release_index._download_stac_catalog,
        release_index._read_remote_index_file,
    ):
        monkeypatch.setattr(function.retry, "wait", wait_none())
    return tmp_path


def test_download_repeated_after_temporary_error(
    empty_index_cache: Path, requests_mock: Mocker
) -> None:
    """Test if requests are repeated after a temporary error."""
    responses = [{"status_code": 503}, {"status_code": 429}, {"text": "[]"}]
    request = requests_mock.get(f"{INDEX_CONTENT_URL}release_index_content.json", responses)

    assert download_existing_release_index(TEST_RELEASE_VERSION)
    assert request.call_count == 3


def test_missing_index_not_repeated(empty_index_cache: Path, requests_mock: Mocker) -> None:
    """Test if a missing index is reported after a single request."""
    request = requests_mock.get(f"{INDEX_CONTENT_URL}release_index_content.json", status_code=404)

    assert not download_existing_release_index(TEST_RELEASE_VERSION)
    assert request.call_count == 1


def test_index_generated_after_failed_download(
    empty_index_cache: Path, requests_mock: Mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test if only the requested index is generated when its file cannot be downloaded."""
    index_content = [{"theme": "base", "type": "water", "sha": "abc"}]
    requests_mock.get(f"{INDEX_CONTENT_URL}release_index_content.json", json=index_content)
    file_request = requests_mock.get(f"{INDEX_CONTENT_URL}base_water.parquet", status_code=503)
    row_groups = pd.DataFrame(
        {
            "filename": ["release/theme=base/type=water/file.parquet"],
            "row_group": [0],
            "xmin": [0.0],
            "ymin": [0.0],
            "xmax": [1.0],
            "ymax": [1.0],
        }
    )
    dataset_paths = []

    def get_rects_parallel(dataset_path: str, **_: Any) -> pd.DataFrame:
        dataset_paths.append(dataset_path)
        return row_groups.copy()

    monkeypatch.setattr(
        "overturemaestro._generate_bbox_index.get_rects_parallel", get_rects_parallel
    )

    with pytest.warns(UserWarning, match="503"):
        index = load_release_index("base", "water", TEST_RELEASE_VERSION)

    assert file_request.call_count == 6
    assert index["filename"].to_list() == row_groups["filename"].to_list()
    assert [path.split("/")[-2:] for path in dataset_paths] == [["theme=base", "type=water"]]

    # Whole release is generated only on demand, also when just a list of files has been downloaded
    (empty_index_cache / "base_water.parquet").unlink()
    assert generate_release_index(TEST_RELEASE_VERSION)
    assert not generate_release_index(TEST_RELEASE_VERSION)
    assert dataset_paths[1].endswith(TEST_RELEASE_VERSION)


def test_remote_index_repeated_after_temporary_error(
    empty_index_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test if streaming of a remote index is repeated after a temporary error."""
    file = io.BytesIO()
    gpd.GeoDataFrame({"row_group": [0]}, geometry=[box(0, 0, 1, 1)], crs=4326).to_parquet(
        file, schema_version="1.1.0", write_covering_bbox=True
    )
    responses = [ClientResponseError(None, (), status=503), file.getvalue()]

    def cat_file(_: HTTPFileSystem, url: str) -> Any:
        assert url == f"{INDEX_CONTENT_URL}base_water.parquet"
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(HTTPFileSystem, "cat_file", cat_file)

    index = load_release_index(
        "base", "water", TEST_RELEASE_VERSION, geometry_filter=box(0, 0, 1, 1), remote_index=True
    )

    assert index["row_group"].to_list() == [0]
    assert not list(empty_index_cache.iterdir())


def test_release_versions_repeated_after_temporary_error(
    empty_index_cache: Path, requests_mock: Mocker
) -> None:
    """Test if loading of release versions is repeated after a temporary error."""
    catalog = {"links": [{"rel": "child", "href": "./2026-12-16.0/catalog.json"}]}
    request = requests_mock.get(STAC_CATALOG_URL, [{"status_code": 429}, {"json": catalog}])

    assert get_newest_release_version() == "2026-12-16.0"
    assert request.call_count == 2
