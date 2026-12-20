"""Annotations of a genome: genes and regions of interest."""

import gzip
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd

COLUMNS = ["start", "end", "name", "strand", "note"]
"""The columns of an annotation table, in this order."""

SUFFIXES = {".gff": "gff", ".gff3": "gff", ".bed": "bed"}
"""The file formats that can be read, by file name suffix."""

BED_HEADERS = ("track", "browser")
"""The first words of the BED lines that are not data."""

SHOWN_NAMES = 5
"""How many sequence names an error about a missing sequence lists."""


def read_annotations(
    path: str | Path,
    sequence: str,
    feature: str = "gene",
) -> pd.DataFrame:
    r"""Read the annotations of one sequence from a GFF3 or BED file.

    The format is taken from the suffix of the file name (`.gff`, `.gff3`
    or `.bed`, also with `.gz` after it). The result uses the coordinates of
    tskit: counting from 0, with the end not included.

    Args:
        path: The file to read.
        sequence: Name of the chromosome or scaffold to keep, as written in
            the first column of the file.
        feature: For GFF3, the type of feature to keep (the third column),
            for example `gene` or `exon`. Not used for BED.

    Returns:
        Table with one row per feature, sorted by start, and the columns
        `start` and `end` (integers, in base pairs), `name`, `strand`
        (`+`, `-` or empty) and `note`. The name is the `Name` or else the
        `ID` of a GFF3 feature, and the fourth column of BED, or else the
        interval, like `100-200`. The table has no rows if the sequence has
        no such feature.

    Raises:
        ValueError: If the suffix is not one that is read, if a line is
            malformed, or if the file has no line on `sequence`.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = Path(folder) / "genes.bed"
        ...     _ = path.write_text("chr1\t10\t20\tgeneA\t0\t-\n")
        ...     table = read_annotations(path, "chr1")
        >>> table[["start", "end", "name", "strand"]].values.tolist()
        [[10, 20, 'geneA', '-']]
    """
    path = Path(path)
    kind = _format_of(path)
    seen: set[str] = set()
    rows: list[tuple] = []
    with _open(path) as handle:
        for number, line in _lines(handle, kind):
            parse = _parse_gff if kind == "gff" else _parse_bed
            parsed = parse(line, number, path)
            seen.add(parsed[0])
            if parsed[0] == sequence and (
                kind == "bed" or parsed[1] == feature
            ):
                rows.append(parsed[2:])
    if sequence not in seen:
        raise ValueError(_missing_sequence(path, sequence, seen))
    table = pd.DataFrame(rows, columns=COLUMNS)
    table = table.astype({"start": "int64", "end": "int64"})
    return table.sort_values(["start", "end"], kind="stable").reset_index(
        drop=True
    )


def assign_lanes(annotations: pd.DataFrame) -> np.ndarray:
    """Put overlapping features in different lanes (rows of a track).

    Goes through the features by start and puts each in the first lane that
    is free at its start. Features that only touch (one ends where the next
    starts) share a lane.

    Args:
        annotations: Table with the columns `start` and `end`, like the
            result of `read_annotations`; any order.

    Returns:
        One lane number per row of `annotations`, in its row order, counting
        from 0. Empty for an empty table.

    Raises:
        ValueError: If a column is missing, or a feature ends before it
            starts.

    Examples:
        >>> table = pd.DataFrame(
        ...     {"start": [0, 5, 10], "end": [10, 15, 20]}
        ... )
        >>> assign_lanes(table).tolist()
        [0, 1, 0]
    """
    missing = [c for c in ("start", "end") if c not in annotations.columns]
    if missing:
        raise ValueError(f"The annotations need the columns {missing}")
    start = annotations["start"].to_numpy()
    end = annotations["end"].to_numpy()
    if (end < start).any():
        raise ValueError("A feature ends before it starts")
    lanes = np.zeros(len(annotations), dtype=int)
    lane_ends: list[int] = []
    for row in np.argsort(start, kind="stable"):
        free = [i for i, last in enumerate(lane_ends) if last <= start[row]]
        lane = free[0] if free else len(lane_ends)
        if lane == len(lane_ends):
            lane_ends.append(end[row])
        else:
            lane_ends[lane] = end[row]
        lanes[row] = lane
    return lanes


def _format_of(path: Path) -> str:
    """Return `gff` or `bed` from the file name, or raise `ValueError`."""
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    kind = SUFFIXES.get(suffixes[-1]) if suffixes else None
    if kind is None:
        raise ValueError(
            f"Cannot tell the format of {path.name}: use the suffix "
            f"{', '.join(SUFFIXES)} (and .gz if compressed)"
        )
    return kind


def _open(path: Path):
    """Open a text file, which may be compressed with gzip."""
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def _lines(handle, kind: str) -> Iterator[tuple[int, str]]:
    """Yield the numbered lines that hold data, without the newline.

    Skips empty lines and comments. In a BED file it also skips the
    `track` and `browser` lines, which have no tabs, so that a record on
    a sequence with one of those names is kept. In a GFF3 file it stops
    at the sequences that can follow the `##FASTA` directive.
    """
    for number, line in enumerate(handle, start=1):
        line = line.rstrip("\r\n")
        if kind == "gff" and line.startswith("##FASTA"):
            return
        words = line.split(None, 1)
        if not words or line.startswith("#"):
            continue
        if kind == "bed" and words[0] in BED_HEADERS and "\t" not in line:
            continue
        yield number, line


def _parse_gff(line: str, number: int, path: Path) -> tuple:
    """Parse a GFF3 line to `(sequence, type, start, end, ...)`."""
    fields = line.split("\t")
    if len(fields) < 9:
        raise ValueError(
            f"{path.name} line {number}: a GFF3 line has 9 tab-separated "
            f"columns, found {len(fields)}"
        )
    start, end = _interval(fields[3], fields[4], 1, number, path)
    attributes = _attributes(fields[8])
    name = attributes.get("Name") or attributes.get("ID")
    name = name or f"{start - 1}-{end}"
    strand = fields[6] if fields[6] in ("+", "-") else ""
    note = attributes.get("Note", "")
    # GFF3 counts from 1 and includes the end.
    return fields[0], fields[2], start - 1, end, name, strand, note


def _parse_bed(line: str, number: int, path: Path) -> tuple:
    """Parse a BED line to `(sequence, "", start, end, ...)`."""
    fields = line.split("\t")
    if len(fields) < 3:
        raise ValueError(
            f"{path.name} line {number}: a BED line has at least 3 "
            f"tab-separated columns, found {len(fields)}"
        )
    start, end = _interval(fields[1], fields[2], 0, number, path)
    name = fields[3] if len(fields) > 3 and fields[3] else ""
    name = name or f"{start}-{end}"
    strand = fields[5] if len(fields) > 5 and fields[5] in ("+", "-") else ""
    return fields[0], "", start, end, name, strand, ""


def _interval(
    first: str, last: str, lowest: int, number: int, path: Path
) -> tuple:
    """Convert two coordinate fields to integers and check them.

    `lowest` is the smallest start the format allows (1 for GFF3, 0 for
    BED).
    """
    try:
        start, end = int(first), int(last)
    except ValueError:
        raise ValueError(
            f"{path.name} line {number}: the start and end must be "
            f"integers, found {first!r} and {last!r}"
        ) from None
    if start < lowest:
        raise ValueError(
            f"{path.name} line {number}: the start {start} is below "
            f"{lowest}, the first position of the format"
        )
    if end < start:
        raise ValueError(
            f"{path.name} line {number}: the end {end} is before the "
            f"start {start}"
        )
    return start, end


def _attributes(text: str) -> dict[str, str]:
    """Split the attributes of a GFF3 line (`key=value;key=value`)."""
    attributes = {}
    for item in text.split(";"):
        key, found, value = item.partition("=")
        if found:
            attributes[key.strip()] = unquote(value)
    return attributes


def _missing_sequence(path: Path, sequence: str, seen: set[str]) -> str:
    """Explain that the file has no line on `sequence`."""
    names = sorted(seen)[:SHOWN_NAMES]
    listed = ", ".join(names) + (", ..." if len(seen) > SHOWN_NAMES else "")
    return f"{path.name} has no line on the sequence {sequence!r}" + (
        f"; it has {listed}" if seen else " (it has no data lines)"
    )
