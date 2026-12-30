# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `False` in `hierarchy_filter`, which removes features with a given name and everything below it, without changing the wide form columns, e.g. all segments without links of primary roads with `{"road": {"primary": {"link": False}}}`, and `True` in a list selecting the whole level, e.g. only primary roads without links with `{"road": {"primary": [True, {"link": False}]}}` ([#121](https://github.com/kraina-ai/overturemaestro/issues/121))

## [0.9.3] - 2026-12-30

### Added

- `hierarchy_depth` for named groups in `hierarchy_filter`, which makes the names in the group columns more detailed or more general without changing the features and their groups, e.g. `gaming_venue|casino` instead of `gaming_venue`. Can be set per group with a dictionary with names of groups as keys
- Dictionary with theme type pairs as keys in the `hierarchy_depth` parameter, where missing pairs use `"auto"`. Functions with the `for_hierarchy_filter` suffix accept it as well
- `get_wide_form_column_names` function returning columns, or possible values of the group columns, for given `hierarchy_filter`, `hierarchy_depth` and theme type pairs, without downloading any features

## [0.9.2] - 2026-12-28

### Fixed

- Always empty wide form columns, e.g. `buildings|building`, returned for `hierarchy_filter` with a numeric or `None` `hierarchy_depth`, for types with features without all hierarchy levels
- Cached results of another filter returned for `pyarrow_filters` and `hierarchy_filter` with more than 20 values in a list, if only the values in the middle were different

## [0.9.1] - 2026-12-27

### Added

- Dictionary with theme type pairs as keys in the `pyarrow_filters` parameter, matched to the downloaded types, so it can be used together with `hierarchy_filter` without theme type pairs. Functions with the `for_hierarchy_filter` suffix accept it as well

## [0.9.0] - 2026-12-27

### Added

- `hierarchy_filter` parameter for raw and wide form functions, selecting features by names from the data hierarchy (theme, type, subtype, class, subclass and places categories) validated against the release, with named groups for the wide form producing a single column per group with the first matching name
- Hierarchy index with all existing names for every type, used by both `hierarchy_filter` and the wide form, with levels detected from the dataset columns. Types missing in the published index are generated locally
- `"auto"` value of `hierarchy_depth` in the wide form, matching the depth to every name selected in `hierarchy_filter`, or using all columns without the filter
- Functions with the `for_hierarchy_filter` suffix, for raw and wide form, downloading data using only a filter and an area, without theme type pairs
- `--hierarchy-filter` and `--hierarchy-filter-file` CLI options
- Example notebook for the hierarchy filter
- Install cells for Google Colab in the example notebooks, replaced by the "Open in Colab" badge in the documentation

### Changed

- Places hierarchy is read from the release data instead of the external taxonomy file. Categories which aren't a primary category of any place, or a parent of one, are no longer available
- Wide form hierarchy levels are read from the hierarchy index of a given release instead of being hardcoded, `hierachy_columns` has been removed from `WideFormDefinition`
- Wide form index has been replaced with the hierarchy index. Its functions have been moved from `overturemaestro.advanced_functions.wide_form` to `overturemaestro.hierarchy_index` and renamed, e.g. `load_hierarchy_release_index`, and its directory name changed from `wide_form_release_indexes` to `hierarchy_release_indexes`, both in the cache and in the repository with published indexes
- Bumped minimal `typer` version to `0.18.0`, since older versions mishandle CLI usage errors with `click>=8.2.0` (traceback instead of an error message, missing required arguments passed as `None`)
- Bumped minimal `aiohttp` version to `3.8.3`, the oldest not yanked version with wheels for Python 3.11

### Fixed

- CLI compatibility with `typer>=0.29.0`, which removed the `click_type` parameter - custom parsers are now passed with `parser` and `metavar`
- Rectangle and point filters returning features that intersect them only with their bounding boxes
- Features touching the bounding box of the geometry filter skipped during the download
- Error when there is no data to download for a geometry filter that isn't a rectangle
- Names of wide form columns ending with `|nan` with `pandas>=3`, for features without all hierarchy levels
- Downloads of precalculated indexes failing on temporary GitHub errors, like `503 Backend.max_conn reached` - requests are now repeated, and if they still fail, the index is generated locally with a warning
- Loading a single release index generating indexes for all types when it cannot be downloaded
- Loading available release versions failing on temporary errors of the Overture Maps STAC catalog, like `429 Too Many Requests` - requests are now repeated
- Generation of the release index being skipped after its interrupted download
- Missing required CLI input now shows a usage error (exit code 2) instead of a traceback on `typer>=0.26.0`
- Total number of steps no longer grows in the middle of a wide form download with a non-rectangular geometry filter

### Removed

- Support for Python 3.10, which has reached its end of life
- `overturemaps` dependency, used only for two small functions adjusting the schema of downloaded files
- `click` from the `cli` optional dependencies, since it's no longer imported directly
- Unused `contextily` from the documentation dependencies

## [0.8.0] - 2026-11-08

### Changed

- Progress of the whole operation is shown in a single live display from `rq_geo_toolkit`, so Jupyter cells don't get empty gaps between steps and parallel downloads don't break each other's progress bars
- Download and wide form operations show numbered steps, steps with nothing to do are shown as skipped
- Bumped minimal `rq_geo_toolkit` version to `2026.11.2`, which marks failed progress steps

### Fixed

- Overlapping operations no longer crash with `LiveError` from concurrent progress displays ([#75](https://github.com/kraina-ai/overturemaestro/issues/75))
- Total elapsed time wasn't printed when `verbosity_mode` was passed positionally or left at its default value
- Added `GITHUB_TOKEN` support and retries on rate limit errors when listing taxonomy releases from GitHub
- Replaced the global DuckDB connection usage to support running functions from multiple threads
- Writing result files atomically to support concurrent runs in the same working directory
- Empty result files now keep only selected columns and the same metadata as downloaded files
- Silent verbosity mode is respected when compressing unsorted result files
- DuckDB connections used for listing wide form columns are closed after use

## [0.7.1] - 2026-10-27

### Fixed

- Changed Python API calls to DuckDB relations after [v2.0 release](https://duckdb.org/docs/2.0/clients/python/migration)

## [0.7.0] - 2026-10-02

### Fixed

- Deprecated old `categories` field in the `places` schema in favour of the new `taxonomy` field.
- Parsing release versions from the STAC catalog with absolute `href` links (implemented by [@tunglinn](https://github.com/tunglinn))
- Added automatic local indexes generation inside the `get_available_theme_type_pairs` function
- Check if cache directory exists before deleting it inside `clear_release_indexes_cache` function

## [0.6.1] - 2026-05-07

### Changed

- Removed `h3`, `s2` and `python-geohash` dependencies from the `cli` group and replaced them with `h3` DuckDB extension and `s2sphere` Python library

## [0.6.0] - 2026-04-19

### Added

- Support for Python 3.13

### Changed

- Replaced release versions checking from GitHub to the official STAC catalog file
- Simplified release index generation by removing row group splitting utilizing new sorted by geometry release structure

### Removed

- Support for Python 3.9
- `scikit-learn` and `polars` from dependencies

## [0.5.0] - 2025-08-03

### Added

- Progress bar for sorting operation

### Changed

- Bumped `geoarrow-rust-core` minimal version to `0.4.0`
- Bumped internal `rq_geo_toolkit` library

## [0.4.2] - 2025-05-15

### Changed

- Bumped internal `rq_geo_toolkit` library and sped up file sorting

## [0.4.1] - 2025-05-03

### Added

- Typing stubs for mypy

## [0.4.0] - 2025-04-14

### Added

- Option to specify compression and compression\_level for result parquet files

### Changed

- Bumped minimal DuckDB version to 1.1.2
- Refactored sorting algorithm and added dedicated compression function
- Refactored components logic and exported it to an external library

### Fixed

- Removed duplicate geo metadata entry in the sorted geoparquet schema
- Compressed number of columns in wide format to integers indexes before sorting

## [0.3.2] - 2025-03-21

### Fixed

- Copy original parquet file schema metadata during geometries sorting

## [0.3.1] - 2025-03-11

### Fixed

- Create a working directory during sorting operation if it doesn't exist
- Pass a working directory to the sorting operation during release index generation

## [0.3.0] - 2025-03-10

### Added

- Option to sort result files by geometry to reduce file size

### Changed

- Default result parquet file compression from `snappy` to `zstd`
- Number of rows in a parquet row group to `100000`

## [0.2.6] - 2025-01-26

### Fixed

- Function detection in `elapsed_time_decorator` for Google Colab environment

## [0.2.5] - 2025-01-22

### Added

- Option to pass list of `hierarchy_depth` values for multiple theme / type pairs
- Info about current theme / type pair to the `HierarchyDepthOutOfBoundsWarning`

## [0.2.4] - 2025-01-19

### Added

- Places hierarchy based on the official taxonomy [#63](https://github.com/kraina-ai/overturemaestro/issues/63)
- Option to change minimal confidence score for places and select only primary category for the wide form transformation [#63](https://github.com/kraina-ai/overturemaestro/issues/63)

### Changed

- Added option to use any non-negative integer as a `hierarchy_depth` value for wide form processing [#64](https://github.com/kraina-ai/overturemaestro/issues/64)
- Shortened hash parts for generated file names to 8 characters per part

### Fixed

- Bug where a constant value has been overwritten instead of being copied before modifying

## [0.2.3] - 2025-01-17

### Fixed

- Changed wide format places definition for older release versions
- Changed get all columns function for wide format places definition
- Bug where code crashed when release index hit zero matches [#11](https://github.com/kraina-ai/overturemaestro/issues/11)

## [0.2.2] - 2025-01-17

### Fixed

- Changed wide format definitions for different release versions

## [0.2.1] - 2025-01-17

### Added

- Wide format release index to precalculate all possible columns [#43](https://github.com/kraina-ai/overturemaestro/issues/43)
- Flag `include_all_possible_columns` to keep or prune empty columns [#43](https://github.com/kraina-ai/overturemaestro/issues/43)
- `overturemaestro.advanced_functions.wide_form.get_all_possible_column_names` for getting a list of all possible column names [#46](https://github.com/kraina-ai/overturemaestro/issues/46)
- `overturemaestro.cache.clear_cache` function for clearing local release index cache from the API

## [0.2.0] - 2025-01-16

### Added

- Automatic total time wrapper decorator to aggregate nested function calls
- Parameter `columns_to_download` for selecting columns to download from the dataset [#23](https://github.com/kraina-ai/overturemaestro/issues/23)
- Option to pass a list of pyarrow filters and columns for download for each theme type pair when downloading multiple datasets at once
- Automatic columns detection in pyarrow filters when passing `columns_to_download`
- New `advanced_functions` module with a `wide` format for machine learning purposes [#38](https://github.com/kraina-ai/overturemaestro/issues/38)

### Fixed

- Replaced urllib HTTPError with requests HTTPError in release index download functions

### Changed

- Refactored available release versions caching [#24](https://github.com/kraina-ai/overturemaestro/issues/24)
- Removed hive partitioned parquet schema columns from GeoDataFrame loading

### Deprecated

- Nested fields in PyArrow filter in CLI is now expected to be separated by a dot, not a comma [#22](https://github.com/kraina-ai/overturemaestro/issues/22)

## [0.1.2] - 2024-12-17

### Added

- Option to pass max number of workers for downloading the data [#30](https://github.com/kraina-ai/overturemaestro/issues/30)

## [0.1.1] - 2024-11-24

### Changed

- Modified release index consolidation script

## [0.1.0] - 2024-10-31

### Added

- CLI [#3](https://github.com/kraina-ai/overturemaestro/issues/3)
- Option to filter data with bounding box [#4](https://github.com/kraina-ai/overturemaestro/issues/4)
- Tests for the library [#6](https://github.com/kraina-ai/overturemaestro/issues/6)
- Automatic newest release version loading [#7](https://github.com/kraina-ai/overturemaestro/issues/7)
- Library docs [#2](https://github.com/kraina-ai/overturemaestro/issues/2)
- README content
- Verbosity modes
- Total operation time
- Overloads for the functions typing
- Function for displaying all available release versions
- GitHub Action workflows for docs deployment

### Changed

- Moved location of the pregenerated release indexes to the global cache [#19](https://github.com/kraina-ai/overturemaestro/issues/19)
- Moved `scikit-learn` and `polars` to the dedicated dependency group [#9](https://github.com/kraina-ai/overturemaestro/issues/9)
- Sped up intersection algorithm
- Reduced number of max concurrent connections for parquet files download

### Fixed

- Memory leak during concurrent parquet files download
- Added automatic retry for downloads with 10 retries

## [0.0.3] - 2024-09-08

### Added

- Alternative bounding box related functions for downloading data

## [0.0.2] - 2024-09-06

### Added

- Basic library tests
- CI/CD workflows

### Fixed

- Added missing Pooch and geoarrow-rust-core dependencies
- Cleaned other dependencies
- Changed forward slashes in URLs on Windows

## [0.0.1] - 2024-09-02

### Added

- Release index generation
- Functions for downloading the data using generated indexes
- Function for displaying available theme and type values

[Unreleased]: https://github.com/kraina-ai/overturemaestro/compare/0.9.3...HEAD

[0.9.3]: https://github.com/kraina-ai/overturemaestro/compare/0.9.2...0.9.3

[0.9.2]: https://github.com/kraina-ai/overturemaestro/compare/0.9.1...0.9.2

[0.9.1]: https://github.com/kraina-ai/overturemaestro/compare/0.9.0...0.9.1

[0.9.0]: https://github.com/kraina-ai/overturemaestro/compare/0.8.0...0.9.0

[0.8.0]: https://github.com/kraina-ai/overturemaestro/compare/0.7.1...0.8.0

[0.7.1]: https://github.com/kraina-ai/overturemaestro/compare/0.7.0...0.7.1

[0.7.0]: https://github.com/kraina-ai/overturemaestro/compare/0.6.1...0.7.0

[0.6.1]: https://github.com/kraina-ai/overturemaestro/compare/0.6.0...0.6.1

[0.6.0]: https://github.com/kraina-ai/overturemaestro/compare/0.5.0...0.6.0

[0.5.0]: https://github.com/kraina-ai/overturemaestro/compare/0.4.2...0.5.0

[0.4.2]: https://github.com/kraina-ai/overturemaestro/compare/0.4.1...0.4.2

[0.4.1]: https://github.com/kraina-ai/overturemaestro/compare/0.4.0...0.4.1

[0.4.0]: https://github.com/kraina-ai/overturemaestro/compare/0.3.2...0.4.0

[0.3.2]: https://github.com/kraina-ai/overturemaestro/compare/0.3.1...0.3.2

[0.3.1]: https://github.com/kraina-ai/overturemaestro/compare/0.3.0...0.3.1

[0.3.0]: https://github.com/kraina-ai/overturemaestro/compare/0.2.6...0.3.0

[0.2.6]: https://github.com/kraina-ai/overturemaestro/compare/0.2.5...0.2.6

[0.2.5]: https://github.com/kraina-ai/overturemaestro/compare/0.2.4...0.2.5

[0.2.4]: https://github.com/kraina-ai/overturemaestro/compare/0.2.3...0.2.4

[0.2.3]: https://github.com/kraina-ai/overturemaestro/compare/0.2.2...0.2.3

[0.2.2]: https://github.com/kraina-ai/overturemaestro/compare/0.2.1...0.2.2

[0.2.1]: https://github.com/kraina-ai/overturemaestro/compare/0.2.0...0.2.1

[0.2.0]: https://github.com/kraina-ai/overturemaestro/compare/0.1.2...0.2.0

[0.1.2]: https://github.com/kraina-ai/overturemaestro/compare/0.1.1...0.1.2

[0.1.1]: https://github.com/kraina-ai/overturemaestro/compare/0.1.0...0.1.1

[0.1.0]: https://github.com/kraina-ai/overturemaestro/compare/0.0.3...0.1.0

[0.0.3]: https://github.com/kraina-ai/overturemaestro/compare/0.0.2...0.0.3

[0.0.2]: https://github.com/kraina-ai/overturemaestro/compare/0.0.1...0.0.2

[0.0.1]: https://github.com/kraina-ai/overturemaestro/releases/tag/0.0.1
