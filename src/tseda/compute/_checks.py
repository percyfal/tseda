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
