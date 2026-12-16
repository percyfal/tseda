"""Labels for the axes of the data frames the compute functions return."""

from collections.abc import Hashable, Iterable

import pandas as pd


def key_index(keys: Iterable[Hashable]) -> pd.Index:
    """Build an axis from arbitrary hashable keys, unchanged.

    Letting pandas infer the type would turn `None` into NaN, round large
    integers, and turn tuples into a multi-level index.

    Args:
        keys: Labels, e.g. the keys of a sample set mapping.

    Returns:
        Index of dtype `object` holding the keys as given.
    """
    return pd.Index(list(keys), dtype=object, tupleize_cols=False)
