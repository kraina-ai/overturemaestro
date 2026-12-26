"""Functions for reading the hierarchy of Overture Maps places."""

from collections.abc import Iterable, Sequence
from operator import itemgetter

import pandas as pd
from rq_geo_toolkit.duckdb import temporary_duckdb_connection

from overturemaestro.hierarchy_index import DATASET_PATH, PLACES_CATEGORY_COLUMN


def _read_places_hierarchy(release: str) -> pd.DataFrame:
    """
    Read all categories of places with their paths in the taxonomy.

    Categories used only as alternates are skipped, since their paths are unknown.
    """
    with temporary_duckdb_connection() as connection:
        for extension in ("spatial", "httpfs"):
            connection.install_extension(extension)
            connection.load_extension(extension)

        dataset_path = f"s3://{DATASET_PATH}/{release}/theme=places/type=place/*"

        # single places have a wrong hierarchy, so the most common one is used
        primary_hierarchies = connection.sql(
            f"""
            SELECT mode(taxonomy.hierarchy)
            FROM read_parquet('{dataset_path}', hive_partitioning=false)
            WHERE taxonomy.primary IS NOT NULL
            GROUP BY taxonomy.primary
            """
        ).fetchall()

    return _build_places_hierarchy([hierarchy for (hierarchy,) in primary_hierarchies])


def _build_places_hierarchy(hierarchies: Iterable[Sequence[str]]) -> pd.DataFrame:
    """Get paths of all categories, including parents not used directly by any place."""
    paths = {
        hierarchy[depth - 1]: tuple(hierarchy[:depth])
        for hierarchy in hierarchies
        for depth in range(1, len(hierarchy) + 1)
    }
    max_depth = max(map(len, paths.values()), default=0)
    df = pd.DataFrame(
        (category, *path, *[None] * (max_depth - len(path)))
        for category, path in sorted(paths.items(), key=itemgetter(1))
    )
    df.columns = [PLACES_CATEGORY_COLUMN, *map(str, range(1, len(df.columns)))]
    return df
