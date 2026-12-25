"""Checks of the inputs that the plots share."""

from collections.abc import Hashable, Sequence


def check_unique_names(keys: Sequence[Hashable], names: Sequence[str]) -> None:
    """Check that no two sample sets have the same name.

    The name labels a sample set in a plot and looks up its colour, so two
    sets with one name could not be told apart.

    Args:
        keys: The key of each sample set.
        names: The name of each sample set, in the order of `keys`.

    Raises:
        ValueError: If two sample sets have the same name; the message
            names the name and the keys.

    Examples:
        >>> check_unique_names(["a", "b"], ["x", "y"])
        >>> check_unique_names(["a", "b"], ["x", "x"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: Sample sets 'a' and 'b' have the same name 'x'; ...
    """
    seen: dict[str, Hashable] = {}
    for key, name in zip(keys, names, strict=True):
        if name in seen:
            raise ValueError(
                f"Sample sets {seen[name]!r} and {key!r} have the same name "
                f"{name!r}; give them different names"
            )
        seen[name] = key
