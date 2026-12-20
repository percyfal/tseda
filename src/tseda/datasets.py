"""Example data sets that are too large for the repository.

The data sets are hosted on Zenodo and on the web site of a genome
database. `fetch` downloads one once, checks that it is the file that was
registered (by its SHA-256 hash) and keeps it in a cache directory, so that
later calls return the file at once.

Examples:
    >>> DATASETS["monkeyflower"].doi
    '10.5281/zenodo.25282768'
"""

import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

CHUNK_SIZE = 1024 * 1024
"""Number of bytes read at a time when downloading and hashing."""


@dataclass(frozen=True)
class Dataset:
    """A data set that can be downloaded.

    Attributes:
        name: Short name, used to ask for the data set.
        filename: Name of the file in the cache directory.
        url: Where to download the file from.
        sha256: SHA-256 hash of the file, as hexadecimal digits.
        size: Size of the file in bytes.
        doi: DOI of the version of the record that holds the file, or
            `None` if the file has none.
        license: Licence of the data, or `None` if it is not known here
            (see the source).
        description: What the data set is.
        source: Where the file comes from, in words.
    """

    name: str
    filename: str
    url: str
    sha256: str
    size: int
    doi: str | None
    license: str | None
    description: str
    source: str = "Zenodo"


DATASETS = {
    "monkeyflower": Dataset(
        name="monkeyflower",
        filename="monkeyflower.tseda",
        url=(
            "https://zenodo.org/api/records/25282768/files/"
            "variants.stankowski.filter.snp.biallelic.LG4.dated.trees.tseda/"
            "content"
        ),
        sha256=(
            "6def79a4ef1e282f804d021ca033ebd45d40075a14100a56553c2b7577336858"
        ),
        size=114481075,
        doi="10.5281/zenodo.25282768",
        license="CC-BY-4.0",
        description=(
            "Dated tree sequence of linkage group 4 of 74 haplotypes of 37 "
            "bush monkeyflowers (Diplacus, formerly Mimulus), in the format "
            "that `tseda serve` reads."
        ),
    ),
    "monkeyflower-genes": Dataset(
        name="monkeyflower-genes",
        filename="monkeyflower-genes.gff",
        url=(
            "http://mimubase.org/FTP/Genomes/Maurantiacus_v1.0/"
            "MAUR_annotation_functional_submission.gff"
        ),
        sha256=(
            "c6013df394ad0cfa8115e4c681a0cb01faa5f77c60fc07f7c358b40c4998e56c"
        ),
        size=34294234,
        doi=None,
        license=None,
        description=(
            "Gene annotation (GFF3, 338 sequences) of the reference genome "
            "Maurantiacus v1.0 of the bush monkeyflower, from mimubase.org. "
            "Show the genes of linkage group 4 above the statistics with "
            "`tseda serve FILE --annotation GFF --sequence LG4`."
        ),
        source="mimubase.org",
    ),
}
"""The known data sets, by name."""


def default_directory() -> Path:
    """Return the directory where downloaded data sets are kept.

    It is `$TSEDA_DATA_DIR` if that is set, and otherwise `tseda` in the
    cache directory of the user (`$XDG_CACHE_HOME`, or `~/.cache`).
    """
    chosen = os.environ.get("TSEDA_DATA_DIR")
    if chosen:
        return Path(chosen)
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "tseda"


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hash of a file, as hexadecimal digits."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(
    dataset: str | Dataset = "monkeyflower",
    directory: str | Path | None = None,
    on_download: Callable[["Dataset"], None] | None = None,
) -> Path:
    """Return the path of a data set, downloading it if it is not there.

    A file that is already in the directory is used if its hash is the
    registered one. A file with that name and another hash is never
    replaced, since it may be the user's own: move or remove it first. The
    data are written under a temporary name and renamed when their hash is
    right, so a failed download leaves no file that looks complete.

    Args:
        dataset: A name in `DATASETS`, or a `Dataset`.
        directory: Where to keep the file; see `default_directory`.
        on_download: Called with the data set just before a download
            starts (not when the file is already there), for example to
            tell the user to wait.

    Returns:
        Path of the file.

    Raises:
        ValueError: If the name is unknown, if the directory has a file of
            that name with another hash, or if the downloaded data do not
            have the registered hash (they are then removed).
        OSError: If the download fails (`urllib.error.URLError` is one).
    """
    if isinstance(dataset, str):
        if dataset not in DATASETS:
            raise ValueError(
                f"Unknown data set {dataset!r}; use one of {sorted(DATASETS)}"
            )
        dataset = DATASETS[dataset]
    folder = Path(directory) if directory is not None else default_directory()
    target = folder / dataset.filename
    if target.exists():
        if sha256_of(target) == dataset.sha256:
            return target
        raise ValueError(
            f"{target} exists but is not the registered file of "
            f"{dataset.name!r} (hash {dataset.sha256}); move or remove it, "
            "or choose another directory"
        )
    folder.mkdir(parents=True, exist_ok=True)
    if on_download is not None:
        on_download(dataset)
    _download(dataset, target)
    return target


def _download(dataset: Dataset, target: Path) -> None:
    """Download a data set to `target`, if size and hash are right.

    The data go to a temporary file of their own in the same folder, so
    that overlapping downloads of the same data set never publish or remove
    each other's files. At most the registered number of bytes is written.
    """
    handle, name = tempfile.mkstemp(
        dir=target.parent, prefix=target.name + ".", suffix=".part"
    )
    partial = Path(name)
    digest = hashlib.sha256()
    written = 0
    try:
        with (
            os.fdopen(handle, "wb") as out,
            urllib.request.urlopen(dataset.url, timeout=60) as response,
        ):
            while chunk := response.read(CHUNK_SIZE):
                written += len(chunk)
                if written > dataset.size:
                    raise ValueError(
                        f"The download of {dataset.name!r} is larger than "
                        f"the registered {dataset.size} bytes; stopped"
                    )
                out.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != dataset.sha256:
            raise ValueError(
                f"The downloaded file of {dataset.name!r} has the hash "
                f"{digest.hexdigest()}, not the registered {dataset.sha256}"
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
