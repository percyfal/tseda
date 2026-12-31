import pathlib
import zlib
from typing import Callable

import click
import panel as pn  # noqa
from click.decorators import FC

from tseda.logging import cli_logger as logger  # noqa
from tseda.logging import log_level

from . import (
    app,  # noqa
    config,  # noqa
    datasets,  # noqa
    model,  # noqa
)
from . import preprocess as preprocess_  # noqa
from .compute import check_intervals, read_accessible, read_annotations
from .datastore import check_population_names
from .model import TSModel  # noqa


def log_filter_option(expose_value: bool = False) -> Callable[[FC], FC]:
    """Disable logging filters"""
    return click.option(
        "--no-log-filter",
        default=False,
        is_flag=True,
        expose_value=expose_value,
        help="Do not filter the output log (advanced debugging only)",
    )


@click.group()
def cli():
    """Command line interface for tseda."""


@cli.command()
@click.argument("tszip_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False),
    default=None,
    help=(
        "Optional output filename, defaults to tszip_path "
        "with .tseda extension"
    ),
)
@log_filter_option()
@log_level()
def preprocess(tszip_path, output):
    """Preprocess a tskit tree sequence or tszip file, producing a .tseda file.

    Calls preprocess.
    """
    tszip_path = pathlib.Path(tszip_path)
    if output is None:
        output = tszip_path.with_suffix(".tseda")

    preprocess_.preprocess(tszip_path, output, show_progress=True)


@cli.command()
@click.argument(
    "name",
    type=click.Choice(sorted(datasets.DATASETS)),
    default="monkeyflower",
)
@click.option(
    "--directory",
    "-d",
    type=click.Path(file_okay=False),
    default=None,
    help=(
        "Directory to keep the file in (default: $TSEDA_DATA_DIR, or the "
        "tseda directory of the user cache)"
    ),
)
@log_filter_option()
@log_level()
def example(name, directory):
    """Download an example data set and print the path of its tseda file.

    The file is downloaded once, checked and kept; the path can be given to
    `tseda serve` (a gene annotation is given to `tseda serve` with
    `--annotation`). The data sets are hosted on Zenodo and mimubase.org.
    """
    dataset = datasets.DATASETS[name]
    licence = dataset.license or f"not stated here, see {dataset.source}"
    click.echo(f"{dataset.description} Licence: {licence}.", err=True)
    if dataset.doi:
        click.echo(f"DOI: https://doi.org/{dataset.doi}", err=True)
    else:
        click.echo(f"Source: {dataset.url}", err=True)
    path = datasets.fetch(
        dataset,
        directory,
        on_download=lambda data: click.echo(
            f"Downloading {data.size / 1e6:.0f} MB, please wait ...", err=True
        ),
    )
    click.echo(path)


def check_sequence_given(annotation, accessible, sequence):
    """Check that `--sequence` is given with the files that need it.

    Args:
        annotation: Path of the annotation file, or `None`.
        accessible: Path of the BED file of accessible regions, or `None`.
        sequence: Name of the sequence of the files, or `None`.

    Raises:
        click.UsageError: If a file is given without `sequence`, or
            `sequence` without a file.
    """
    if (annotation is None and accessible is None) == (sequence is None):
        return
    raise click.UsageError(
        "--annotation, --accessible and --sequence go together: the tree "
        "sequence does not name its sequence, so say which one of the file "
        "it is (--sequence needs --annotation or --accessible, and each of "
        "them needs --sequence)"
    )


def load_accessible(accessible, sequence):
    """Read the accessible regions given to `serve`, or return `None`.

    Args:
        accessible: Path of the BED file, or `None`.
        sequence: Name of the sequence of the file that the tree sequence
            covers.

    Returns:
        The table of `tseda.compute.read_accessible`, or `None`.

    Raises:
        click.UsageError: If the file cannot be read (it is not a BED
            file, is missing, unreadable or a damaged gzip file), or has no
            line on `sequence`.
    """
    if accessible is None:
        return None
    try:
        return read_accessible(accessible, sequence)
    except (ValueError, OSError, EOFError, zlib.error) as error:
        raise click.UsageError(f"cannot read {accessible}: {error}") from error


def fit_accessible(table, length, sequence):
    """Cut the accessible regions to the tree sequence and report them.

    A region that ends beyond the sequence is shortened and one that starts
    beyond it is dropped, with a warning (the sequence name is probably
    wrong), because the plots refuse regions outside the sequence. Regions
    of length 0 hold no base pair and are dropped.

    Args:
        table: Regions with the columns `start` and `end`.
        length: Length of the tree sequence in base pairs.
        sequence: Name of the sequence, for the messages.

    Returns:
        The table of the regions inside the sequence.

    Raises:
        click.UsageError: If no region is inside the sequence.
    """
    table = table[table["end"] > table["start"]]
    beyond = int((table["end"] > length).sum())
    if beyond > 0:
        click.echo(
            f"Warning: {beyond} of {len(table)} accessible regions end "
            f"beyond the length of the tree sequence ({length:g} bp); "
            f"is {sequence!r} the right sequence?",
            err=True,
        )
        table = table[table["start"] < length]
        table = table.assign(end=table["end"].clip(upper=length))
    if table.empty:
        raise click.UsageError(
            f"no accessible region of {sequence!r} is inside the tree "
            f"sequence, which is {length:g} bp long"
        )
    merged = check_intervals(table, length)
    share = (merged[:, 1] - merged[:, 0]).sum() / length
    click.echo(
        f"Accessible: {100 * share:.0f}% of the {length:,.0f} bp of the tree "
        "sequence",
        err=True,
    )
    return table


def load_annotations(annotation, sequence, feature):
    """Read the annotations given to `serve`, or return `None` if none.

    Args:
        annotation: Path of the GFF3 or BED file, or `None`.
        sequence: Name of the sequence of the file that the tree sequence
            covers.
        feature: Feature type to show from a GFF3 file.

    Returns:
        The table of `tseda.compute.read_annotations`, or `None`.

    Raises:
        click.UsageError: If the file cannot be read (it is missing,
            unreadable or a damaged gzip file), or it has nothing to show.
    """
    if annotation is None:
        return None
    try:
        table = read_annotations(annotation, sequence, feature=feature)
    except (ValueError, OSError, EOFError, zlib.error) as error:
        raise click.UsageError(f"cannot read {annotation}: {error}") from error
    if table.empty:
        raise click.UsageError(
            f"{annotation} has no features to show on {sequence!r} "
            f"(feature type {feature!r} for a GFF3 file)"
        )
    return table


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--port", default=8080, help="Port to serve on")
@click.option(
    "--show/--no-show",
    default=False,
    help="Open the app in a web browser (default: do not open one)",
)
@click.option(
    "--admin", default=False, is_flag=True, help="Add bokeh admin panel"
)
@click.option(
    "--map/--no-map",
    "show_map",
    default=True,
    help=(
        "Show the map on the Individuals & sets and iGNN pages (default: "
        "show it); --no-map leaves it out, for example for data without "
        "locations, and no map tiles are loaded"
    ),
)
@click.option(
    "--config/--no-config",
    "configs",
    default=True,
    help=(
        "Offer to save and load configurations of the sample sets you made, "
        "in a file next to the data file, and open the one used last "
        "(default: on); --no-config starts with the sample sets of the data "
        "and shows no card"
    ),
)
@click.option(
    "--annotation",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "GFF3 (.gff, .gff3) or BED (.bed) file of genes or regions, which "
        "are shown above the statistics plots; needs --sequence"
    ),
)
@click.option(
    "--accessible",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "BED (.bed, .bed.gz) file of the accessible regions of the genome: "
        "the statistics plots leave out sites and trees in the rest and "
        "divide diversity and divergence by the accessible length of each "
        "window; needs --sequence"
    ),
)
@click.option(
    "--sequence",
    default=None,
    help=(
        "Name of the sequence of the annotation and accessible files that "
        "the tree sequence covers, for example LG4; needs --annotation or "
        "--accessible"
    ),
)
@click.option(
    "--feature",
    default="gene",
    show_default=True,
    help="Feature type to show from a GFF3 annotation file",
)
@log_filter_option()
@log_level()
def serve(
    path,
    port,
    show,
    admin,
    show_map,
    configs,
    annotation,
    accessible,
    sequence,
    feature,
):
    """Run the tseda datastore server, version based on View base class.

    Genes or regions can be shown above the statistics plots:
    `--annotation genes.gff --sequence LG4`. The statistics can leave out
    the part of the genome that cannot be used: `--accessible mask.bed
    --sequence LG4`. The map is left out with `--no-map`.
    """
    check_sequence_given(annotation, accessible, sequence)
    annotations = load_annotations(annotation, sequence, feature)
    regions = load_accessible(accessible, sequence)
    tsm = TSModel(path)
    try:
        check_population_names(tsm)
    except ValueError as error:
        raise click.UsageError(f"{path}: {error}") from error
    if annotations is not None:
        length = tsm.ts.sequence_length
        beyond = int((annotations["end"] > length).sum())
        if beyond > 0:
            click.echo(
                f"Warning: {beyond} of {len(annotations)} features end "
                f"beyond the length of the tree sequence ({length:g} bp); "
                f"is {sequence!r} the right sequence?",
                err=True,
            )

    if regions is not None:
        regions = fit_accessible(regions, tsm.ts.sequence_length, sequence)

    def session():
        """Build the app of one browser session."""
        return app.create_app(
            tsm,
            title="TSEda Datastore App",
            annotations=annotations,
            accessible=regions,
            show_map=show_map,
            configs=configs,
        ).view()

    logger.info("Starting panel server")
    pn.serve(session, port=port, show=show, verbose=False, admin=admin)


if __name__ == "__main__":
    cli()
