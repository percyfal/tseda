"""Input checks shared by the compute functions."""

from collections.abc import Hashable, Mapping, Sequence


def check_sample_sets(sample_sets: Mapping[Hashable, Sequence[int]]) -> None:
    """Check that there is at least one sample set and none is empty.

    Args:
        sample_sets: Mapping from a label to the sample node ids in that
            set.

    Raises:
        ValueError: If there are no sample sets or a sample set is empty.
    """
    if len(sample_sets) == 0:
        raise ValueError("At least one sample set is required")
    for key, samples in sample_sets.items():
        if len(samples) == 0:
            raise ValueError(f"Sample set {key!r} is empty")


def check_disjoint(sample_sets: Mapping[Hashable, Sequence[int]]) -> None:
    """Check that no sample node occurs twice, in one set or across sets.

    Args:
        sample_sets: Mapping from a label to the sample node ids in that
            set.

    Raises:
        ValueError: If a node is repeated within a set or shared by two
            sets.
    """
    owner: dict[int, Hashable] = {}
    for key, samples in sample_sets.items():
        for node in samples:
            if node not in owner:
                owner[node] = key
            elif owner[node] == key:
                raise ValueError(
                    f"Sample {node} occurs more than once in sample set "
                    f"{key!r}"
                )
            else:
                raise ValueError(
                    f"Sample {node} is in both sample sets "
                    f"{owner[node]!r} and {key!r}; sets must not overlap"
                )
