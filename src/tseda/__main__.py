import pathlib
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
    `tseda serve`. The data sets are hosted on Zenodo.
    """
    dataset = datasets.DATASETS[name]
    click.echo(f"{dataset.description} Licence: {dataset.license}.", err=True)
    click.echo(f"DOI: https://doi.org/{dataset.doi}", err=True)
    path = datasets.fetch(
        dataset,
        directory,
        on_download=lambda data: click.echo(
            f"Downloading {data.size / 1e6:.0f} MB, please wait ...", err=True
        ),
    )
    click.echo(path)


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
@log_filter_option()
@log_level()
def serve(path, port, show, admin):
    """Run the tseda datastore server, version based on View base class."""
    tsm = TSModel(path)

    def session():
        """Build the app of one browser session."""
        return app.create_app(tsm, title="TSEda Datastore App").view()

    logger.info("Starting panel server")
    pn.serve(session, port=port, show=show, verbose=False, admin=admin)


if __name__ == "__main__":
    cli()
