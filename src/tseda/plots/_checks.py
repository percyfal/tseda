"""Checks of the inputs that the plots share."""

import itertools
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


def check_unique_pair_labels(
    keys: Sequence[Hashable], names: Sequence[str]
) -> None:
    """Check that no label of a sample set or of a pair of sets is used twice.

    A plot of pairs labels a pair of sample sets `<name> & <name>`, and a
    set by its name, so a set named `A & B` next to the sets `A` and `B`
    would share a label with their pair, and the curves, the colours and
    the choice of pairs could not be told apart. Names that are unique
    (see `check_unique_names`) can still clash in this way.

    Args:
        keys: The key of each sample set.
        names: The name of each sample set, in the order of `keys`.

    Raises:
        ValueError: If two curves would get the same label; the message
            gives the label and what it stands for.

    Examples:
        >>> check_unique_pair_labels(["a", "b"], ["A", "B"])
        >>> check_unique_pair_labels(  # doctest: +ELLIPSIS
        ...     [0, 1, 2], ["A", "B", "A & B"]
        ... )
        Traceback (most recent call last):
        ...
        ValueError: The label 'A & B' stands for both sample set 2 and ...
    """
    owner: dict[str, str] = {}

    def add(label: str, what: str) -> None:
        if label in owner:
            raise ValueError(
                f"The label {label!r} stands for both {owner[label]} and "
                f"{what}; rename a sample set so that the labels of the "
                "sets and of the pairs of sets differ"
            )
        owner[label] = what

    for key, name in zip(keys, names, strict=True):
        add(name, f"sample set {key!r}")
    for (first, a), (second, b) in itertools.combinations(
        list(zip(keys, names, strict=True)), 2
    ):
        add(f"{a} & {b}", f"the pair of sample sets {first!r} and {second!r}")
