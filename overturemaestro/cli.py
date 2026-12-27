"""CLI module for the OvertureMaestro functions."""

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional, cast

import typer
from rq_geo_toolkit._geopandas_api_version import GEOPANDAS_NEW_API

from overturemaestro._constants import (
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    PARQUET_ROW_GROUP_SIZE,
)

if TYPE_CHECKING:  # pragma: no cover
    from overturemaestro._rich_progress import VERBOSITY_MODE

app = typer.Typer(context_settings={"help_option_names": ["-h", "--help"]}, rich_markup_mode="rich")


def _version_callback(value: bool) -> None:
    if value:
        from overturemaestro import __app_name__, __version__

        typer.echo(f"{__app_name__} {__version__}")
        raise typer.Exit()


def _display_release_versions_callback(ctx: typer.Context, value: bool) -> None:
    if value:
        from rich import print as rprint
        from rich.table import Table

        from overturemaestro import get_available_release_versions

        release_versions = get_available_release_versions()

        table = Table()
        table.add_column("Release Version", no_wrap=True)
        for release_version in release_versions:
            table.add_row(release_version)

        rprint(table)

        raise typer.Exit()


def _display_theme_type_pairs_callback(ctx: typer.Context, value: bool) -> None:
    if value:
        from rich import print as rprint
        from rich.table import Table

        from overturemaestro import get_available_theme_type_pairs, get_newest_release_version

        param_values = {p.name: p.default for p in ctx.command.params}
        param_values.update(ctx.params)
        release_version = cast(
            "str", param_values.get("release_version") or get_newest_release_version()
        )
        theme_type_pairs = get_available_theme_type_pairs(release=release_version)

        table = Table(title=f"{release_version} release")
        table.add_column("Theme", no_wrap=True)
        table.add_column("Type", no_wrap=True)
        for theme_value, type_value in theme_type_pairs:
            table.add_row(theme_value, type_value)

        rprint(table)
        raise typer.Exit()


def _path_callback(ctx: typer.Context, value: Path) -> Path:
    if not Path(value).exists():
        raise typer.BadParameter(f"File not found error: {value}")
    return value


def _empty_path_callback(ctx: typer.Context, value: Path) -> Optional[Path]:
    if not value:
        return None
    return _path_callback(ctx, value)


class BboxGeometryParser:
    """Parser for geometry in bounding box form."""

    name = "BBOX"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        try:
            from shapely import box

            bbox_values = [float(x.strip()) for x in value.split(",")]
            return box(*bbox_values)
        except ValueError:  # ValueError raised when passing non-numbers to float()
            raise typer.BadParameter(
                "Cannot parse provided bounding box."
                " Valid value must contain 4 floating point numbers"
                " separated by commas."
            ) from None


class WktGeometryParser:
    """Parser for geometry in WKT form."""

    name = "TEXT (WKT)"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None
        try:
            from shapely import from_wkt

            return from_wkt(value)
        except Exception:
            raise typer.BadParameter("Cannot parse provided WKT") from None


class GeoJsonGeometryParser:
    """Parser for geometry in GeoJSON form."""

    name = "TEXT (GeoJSON)"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None
        try:
            from shapely import from_geojson

            return from_geojson(value)
        except Exception:
            raise typer.BadParameter("Cannot parse provided GeoJSON") from None


class GeoFileGeometryParser:
    """Parser for geometry in geo file form."""

    name = "PATH"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None

        value = _path_callback(ctx=ctx, value=value)

        try:
            import geopandas as gpd

            gdf = gpd.read_file(value)
            if GEOPANDAS_NEW_API:
                return gdf.union_all()
            else:
                return gdf.unary_union
        except Exception:
            raise typer.BadParameter("Cannot parse provided geo file") from None


class GeocodeGeometryParser:
    """Parser for geometry in string Nominatim query form."""

    name = "TEXT"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None

        try:
            from overturemaestro.geocode import geocode_to_geometry

            return geocode_to_geometry(value)
        except Exception:
            raise typer.BadParameter("Cannot geocode provided Nominatim query") from None


class GeohashGeometryParser:
    """Parser for geometry in string Nominatim query form."""

    name = "TEXT (Geohash)"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None

        try:
            import geopandas as gpd
            from shapely.geometry import box

            from overturemaestro._geohash_parser import geohash_bounds

            geometries = []
            for geohash in value.split(","):
                bounds = geohash_bounds(geohash.strip())
                geometries.append(box(*bounds))
            if GEOPANDAS_NEW_API:
                return gpd.GeoSeries(geometries).union_all()
            else:
                return gpd.GeoSeries(geometries).unary_union
        except Exception:
            raise


class H3GeometryParser:
    """Parser for geometry in string Nominatim query form."""

    name = "TEXT (H3)"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None

        import geopandas as gpd
        from rq_geo_toolkit.duckdb import temporary_duckdb_connection
        from shapely import from_wkt

        geometries = []  # noqa: FURB138
        with temporary_duckdb_connection() as connection:
            connection.install_extension("h3", repository="community")
            connection.load_extension("h3")

            for h3_index in value.split(","):
                stripped_h3_index = h3_index.strip()
                if (
                    not connection.sql(f"SELECT h3_is_valid_cell('{stripped_h3_index}')")
                    .limit(1)
                    .fetchall()[0][0]
                ):
                    raise typer.BadParameter(
                        f"Cannot parse provided H3 value: {stripped_h3_index}"
                    ) from None

                parsed_geometry = from_wkt(
                    connection.sql(f"SELECT h3_cell_to_boundary_wkt('{stripped_h3_index}')")
                    .limit(1)
                    .fetchall()[0][0]
                )

                geometries.append(parsed_geometry)

        if not GEOPANDAS_NEW_API:
            return gpd.GeoSeries(geometries).unary_union

        return gpd.GeoSeries(geometries).union_all()


class S2GeometryParser:
    """Parser for geometry in string Nominatim query form."""

    name = "TEXT (S2)"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None

        import geopandas as gpd
        import s2sphere
        from shapely import Polygon

        geometries = []  # noqa: FURB138
        for s2_index in value.split(","):
            stripped_s2_index = s2_index.strip()
            try:
                s2_cell = s2sphere.Cell(s2sphere.CellId.from_token(stripped_s2_index))
                points = [
                    s2sphere.LatLng.from_point(s2_cell.get_vertex(i)) for i in (0, 1, 2, 3, 0)
                ]
                geometries.append(
                    Polygon([[point.lng().degrees, point.lat().degrees] for point in points])
                )
            except Exception:
                raise typer.BadParameter(
                    f"Cannot parse provided S2 value: {stripped_s2_index}"
                ) from None

        if not GEOPANDAS_NEW_API:
            return gpd.GeoSeries(geometries).unary_union

        return gpd.GeoSeries(geometries).union_all()


class PyArrowExpressionParser:
    """Parser for geometry in string Nominatim query form."""

    name = "FILTER"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if not value:
            return None

        try:
            parts = value.split()

            if len(parts) != 3:
                raise typer.BadParameter(
                    "Provided expression is not in a required format (3 elements in a string)."
                ) from None

            from pyarrow.parquet import filters_to_expression

            # Parse numbers
            if parts[2].replace(".", "", 1).isdigit():
                parts[2] = float(parts[2])

            # TODO: optional - add support for "in" operator with list of values

            # Check if columns are nested
            column_part = parts[0]
            if "." in column_part:
                columns = tuple(column_part.split("."))
                parts = [[columns, parts[1], parts[2]]]
            elif "," in column_part:
                import warnings

                warnings.warn(
                    (
                        "Found columns split by a comma. New suggested format are"
                        " column names separated by a dot. For compatilibity reasons"
                        " OvertureMaestro will split columns separated by a comma,"
                        " but it will result in this warning."
                    ),
                    DeprecationWarning,
                    stacklevel=0,
                )
                columns = tuple(column_part.split(","))
                parts = [[columns, parts[1], parts[2]]]

            pyarrow_filter = filters_to_expression([parts])
            return pyarrow_filter

        except Exception as ex:
            raise typer.BadParameter(
                f"Cannot parse provided PyArrow Expression: {value}."
                " Required format: <column_name> <operator> <value>."
            ) from ex


class HierarchyFilterJsonParser:
    """Parser for hierarchy filter in JSON form."""

    name = "TEXT (JSON)"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if value is None:
            return None
        try:
            hierarchy_filter = json.loads(value)
        except Exception:
            raise typer.BadParameter(f"Cannot parse provided hierarchy filter: {value!r}") from None

        # None means that the option isn't used, so the data wouldn't be filtered
        if hierarchy_filter is None:
            raise typer.BadParameter("Hierarchy filter can't be null.")
        return hierarchy_filter


class HierarchyFilterFileParser(HierarchyFilterJsonParser):
    """Parser for hierarchy filter in file form."""

    name = "PATH"

    def convert(self, value, param=None, ctx=None):  # type: ignore
        """Convert parameter value."""
        if value is None:
            return None

        value = _path_callback(ctx=ctx, value=value)
        if not Path(value).is_file():
            raise typer.BadParameter(f"Hierarchy filter path isn't a file: {value}")

        return super().convert(Path(value).read_text(), param, ctx)  # type: ignore


@app.command()  # type: ignore
def main(
    theme_value: Annotated[
        Optional[str],
        typer.Argument(
            help="Data [bold yellow]theme[/bold yellow] value",
            metavar="theme",
            show_default=False,
        ),
    ] = None,
    type_value: Annotated[
        Optional[str],
        typer.Argument(
            help="Feature [bold yellow]type[/bold yellow] within [yellow]theme[/yellow]",
            metavar="type",
            show_default=False,
        ),
    ] = None,
    release_version: Annotated[
        Optional[str],
        typer.Option(
            "--release-version",
            "--release",
            help=(
                "OvertureMaps dataset release version."
                " If not provided, will automatically select the newest"
                " available version."
            ),
            is_eager=True,
            show_default=False,
        ),
    ] = None,
    geom_filter_bbox: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the"
                " [bold dark_orange]bounding box[/bold dark_orange] format - 4 floating point"
                " numbers separated by commas."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=BboxGeometryParser().convert,
            metavar=BboxGeometryParser.name,
            show_default=False,
        ),
    ] = None,
    geom_filter_file: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the"
                " [bold dark_orange]file[/bold dark_orange] format - any that can be opened by"
                " GeoPandas. Will return the unary union of the geometries in the file."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=GeoFileGeometryParser().convert,
            metavar=GeoFileGeometryParser.name,
            show_default=False,
        ),
    ] = None,
    geom_filter_geocode: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the"
                " [bold dark_orange]string to geocode[/bold dark_orange] format - it will be"
                " geocoded to the geometry using Nominatim API (GeoPy library)."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=GeocodeGeometryParser().convert,
            metavar=GeocodeGeometryParser.name,
            show_default=False,
        ),
    ] = None,
    geom_filter_geojson: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the [bold dark_orange]GeoJSON[/bold dark_orange]"
                " format."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=GeoJsonGeometryParser().convert,
            metavar=GeoJsonGeometryParser.name,
            show_default=False,
        ),
    ] = None,
    geom_filter_index_geohash: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the"
                " [bold dark_orange]Geohash index[/bold dark_orange]"
                " format. Separate multiple values with a comma."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=GeohashGeometryParser().convert,
            metavar=GeohashGeometryParser.name,
            show_default=False,
        ),
    ] = None,
    geom_filter_index_h3: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the [bold dark_orange]H3 index[/bold dark_orange]"
                " format. Separate multiple values with a comma."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=H3GeometryParser().convert,
            metavar=H3GeometryParser.name,
            show_default=False,
        ),
    ] = None,
    geom_filter_index_s2: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the [bold dark_orange]S2 index[/bold dark_orange]"
                " format. Separate multiple values with a comma."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=S2GeometryParser().convert,
            metavar=S2GeometryParser.name,
            show_default=False,
        ),
    ] = None,
    geom_filter_wkt: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Geometry to use as a filter in the [bold dark_orange]WKT[/bold dark_orange]"
                " format."
                " Cannot be used together with other"
                " [bold bright_cyan]geom-filter-...[/bold bright_cyan] parameters."
            ),
            parser=WktGeometryParser().convert,
            metavar=WktGeometryParser.name,
            show_default=False,
        ),
    ] = None,
    pyarrow_filters: Annotated[
        Optional[list[str]],
        typer.Option(
            "--filter",
            "--pyarrow-filter",
            help=(
                "Filters to apply on a pyarrow dataset."
                " Required format: <column(s)> <operator> <value>."
                " Nested column names should be passed separated by a dot."
                " Can pass multiple filters."
            ),
            parser=PyArrowExpressionParser().convert,
            metavar=PyArrowExpressionParser.name,
            show_default=False,
        ),
    ] = None,
    hierarchy_filter: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Names from the data hierarchy below the given type used to filter the data in"
                " the [bold dark_orange]JSON text[/bold dark_orange] form,"
                ' e.g. \'["bridge", "power"]\' for base/infrastructure'
                ' or \'{"road": ["primary"]}\' for transportation/segment.'
                " False cuts off a name with everything below it,"
                ' e.g. \'{"road": {"primary": {"link": false}}}\'.'
                " Levels can't be skipped, except for places categories, which are passed"
                " without nesting, as names from any taxonomy level."
                " Cannot be used together with"
                " [bold bright_cyan]hierarchy-filter-file[/bold bright_cyan]."
            ),
            parser=HierarchyFilterJsonParser().convert,
            metavar=HierarchyFilterJsonParser.name,
            show_default=False,
        ),
    ] = None,
    hierarchy_filter_file: Annotated[
        Optional[str],
        typer.Option(
            help=(
                "Names from the data hierarchy below the given type used to filter the data in"
                " the [bold dark_orange]JSON file[/bold dark_orange] form."
                " Cannot be used together with"
                " [bold bright_cyan]hierarchy-filter[/bold bright_cyan]."
            ),
            parser=HierarchyFilterFileParser().convert,
            metavar=HierarchyFilterFileParser.name,
            show_default=False,
        ),
    ] = None,
    compression: Annotated[
        str,
        typer.Option(
            "--compression",
            help=(
                "Compression algorithm to use for the parquet file."
                " Remember to change compression level together with this parameter"
                " using --compression-level option."
            ),
            show_default=True,
        ),
    ] = PARQUET_COMPRESSION,
    compression_level: Annotated[
        int,
        typer.Option(
            "--compression-level",
            help=(
                "Compression level to use for the parquet file."
                " Remember to change compression algorithm together with this parameter"
                " using --compression option."
            ),
            show_default=True,
        ),
    ] = PARQUET_COMPRESSION_LEVEL,
    row_group_size: Annotated[
        int,
        typer.Option(
            "--row-group-size",
            help=("Approximate number of rows per row group in the final parquet file."),
            show_default=True,
        ),
    ] = PARQUET_ROW_GROUP_SIZE,
    result_file_path: Annotated[
        Optional[Path],
        typer.Option(
            "--output",
            "-o",
            help=(
                "Path where to save final geoparquet file. If not provided, it will be generated"
                " automatically based on the input pbf file name."
            ),
            show_default=False,
        ),
    ] = None,
    ignore_cache: Annotated[
        bool,
        typer.Option(
            "--ignore-cache/",
            "--no-cache/",
            help="Whether to ignore previously precalculated geoparquet files or not.",
            show_default=False,
        ),
    ] = False,
    sort_result: Annotated[
        bool,
        typer.Option(
            "--sort/--no-sort",
            help="Whether to sort the final geoparquet file by geometry or not.",
            show_default=True,
        ),
    ] = True,
    working_directory: Annotated[
        Path,
        typer.Option(
            "--working-directory",
            "--work-dir",
            help=(
                "Directory where to save the parsed parquet and geoparquet files."
                " Will be created if doesn't exist."
            ),
        ),
    ] = "files",  # type: ignore
    silent_mode: Annotated[
        bool,
        typer.Option(
            "--silent/",
            help="Whether to disable progress reporting.",
            show_default=False,
        ),
    ] = False,
    transient_mode: Annotated[
        bool,
        typer.Option(
            "--transient/",
            help="Whether to make more transient (concise) progress reporting.",
            show_default=False,
        ),
    ] = False,
    # allow_uncovered_geometry: Annotated[
    #     bool,
    #     typer.Option(
    #         "--allow-uncovered-geometry/",
    #         help=(
    #             "Suppresses an error if some geometry parts aren't covered by any OSM extract."
    #             " Works only when PbfFileReader is asked to download OSM extracts automatically."
    #         ),
    #         show_default=False,
    #     ),
    # ] = False,
    show_release_versions: Annotated[
        Optional[bool],
        typer.Option(
            "--show-release-versions",
            help="Show available OvertureMaps release versions and exit.",
            callback=_display_release_versions_callback,
            is_eager=False,
        ),
    ] = None,
    show_theme_type_pairs: Annotated[
        Optional[bool],
        typer.Option(
            "--show-theme-type-pairs",
            help="Show available OvertureMaps theme type pairs for the release and exit.",
            callback=_display_theme_type_pairs_callback,
            is_eager=False,
        ),
    ] = None,
    version: Annotated[
        Optional[bool],
        typer.Option(
            "--version",
            "-v",
            help="Show the application's version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
) -> None:
    """
    OvertureMaestro CLI.

    Wraps public functions and prints final path to the saved geoparquet file at the end.
    """
    number_of_geometries_provided = sum(
        geom is not None
        for geom in (
            geom_filter_bbox,
            geom_filter_file,
            geom_filter_geocode,
            geom_filter_geojson,
            geom_filter_index_geohash,
            geom_filter_index_h3,
            geom_filter_index_s2,
            geom_filter_wkt,
        )
    )
    if theme_value is None or type_value is None or number_of_geometries_provided == 0:
        raise typer.BadParameter(
            message=(
                "OvertureMaestro requires theme, type and a geometry filter"
                " (one of --geom-filter-bbox --geom-filter-file, --geom-filter-geocode,"
                " --geom-filter-geojson, --geom-filter-index-geohash,"
                " --geom-filter-index-h3, --geom-filter-index-s2, --geom-filter-wkt)"
                " to download the data."
            ),
        )

    if number_of_geometries_provided > 1:
        raise typer.BadParameter("Provided more than one geometry for filtering")

    if hierarchy_filter is not None and hierarchy_filter_file is not None:
        raise typer.BadParameter("Provided more than one hierarchy filter")

    hierarchy_filter_value = (
        hierarchy_filter if hierarchy_filter is not None else hierarchy_filter_file
    )

    geometry_filter_value = (
        geom_filter_bbox
        or geom_filter_file
        or geom_filter_geocode
        or geom_filter_geojson
        or geom_filter_index_geohash
        or geom_filter_index_h3
        or geom_filter_index_s2
        or geom_filter_wkt
    )

    logging.disable(logging.CRITICAL)

    if transient_mode and silent_mode:
        raise typer.BadParameter("Cannot pass both silent and transient mode at once.")

    verbosity_mode: VERBOSITY_MODE = "verbose"

    if transient_mode:
        verbosity_mode = "transient"
    elif silent_mode:
        verbosity_mode = "silent"

    from overturemaestro import convert_geometry_to_parquet, get_available_theme_type_pairs

    if (theme_value, type_value) not in get_available_theme_type_pairs(
        release=release_version  # type: ignore[arg-type]
    ):
        raise typer.BadParameter(
            f"Dataset of theme = {theme_value} and type = {type_value} doesn't exist."
        )

    if hierarchy_filter_value is not None:
        from overturemaestro.hierarchy_filter import apply_hierarchy_filter
        from overturemaestro.release_index import get_newest_release_version

        try:
            apply_hierarchy_filter(
                theme_type_pairs=[(theme_value, type_value)],
                pyarrow_filters=None,
                hierarchy_filter={theme_value: {type_value: hierarchy_filter_value}},
                release=release_version or get_newest_release_version(),
                include_alternate_categories=False,
            )
        except ValueError as ex:
            raise typer.BadParameter(str(ex)) from None

    pyarrow_filter = None

    if pyarrow_filters:
        import functools
        import operator

        pyarrow_filter = functools.reduce(operator.and_, pyarrow_filters)

    geoparquet_path = convert_geometry_to_parquet(
        theme=theme_value,
        type=type_value,
        geometry_filter=geometry_filter_value,
        release=release_version,
        ignore_cache=ignore_cache,
        working_directory=working_directory,
        result_file_path=result_file_path,
        verbosity_mode=verbosity_mode,
        pyarrow_filter=pyarrow_filter,
        hierarchy_filter=hierarchy_filter_value,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        sort_result=sort_result,
    )

    typer.secho(geoparquet_path, fg="green")
