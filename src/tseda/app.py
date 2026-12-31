"""Main application for tseda.

Provides the DataStoreApp class that is the main application for tseda. The
DataStoreApp subclasses the Viewer class from panel and renders a
panel.FastListTemplate object.
"""

import time

import holoviews as hv
import pandas as pd
import panel as pn
import param
from holoviews import opts
from panel.io.resources import CDN_DIST
from panel.layout import Accordion, Card
from panel.theme.base import Inherit
from panel.theme.fast import Fast
from panel.viewable import Viewer
from panel.widgets import Tabulator

from tseda import config, vpages
from tseda.config_card import ConfigCard, file_info
from tseda.datastore import DataStore, make_tables
from tseda.logging import app_logger as logger
from tseda.model import TSModel
from tseda.selection import Highlight, individual_nodes
from tseda.selection_store import ConfigStore

RAW_CSS = """
        .sidenav#sidebar {
            background-color: WhiteSmoke;
        }
        .title {
            font-size: var(--type-ramp-plus-2-font-size);
        }
        /* The FAST design system paints the body of every card and
           accordion with this colour (#f7f7f7); the variable reaches the
           shadow DOM of the cards, a rule on the cards would not. */
        body,
        fast-design-system-provider {
            --neutral-fill-layer-rest: #ffffff !important;
        }
    """
# The FAST design of Panel paints every second row of a table with
# `--neutral-fill-rest` (grey), which also colours the buttons. This rule goes
# to the shadow DOM of the tables only, and leaves the buttons alone.
WHITE_ROWS_CSS = """
.tabulator .tabulator-row.tabulator-row-even:not(.tabulator-selected, :hover),
.tabulator .tabulator-row.tabulator-row-even:not(.tabulator-selected, :hover)
  .tabulator-cell.tabulator-frozen {
  background-color: #ffffff;
}
.tabulator .tabulator-row {
  border-bottom: 1px solid var(--neutral-stroke-divider-rest);
}
"""


class TsedaFast(Fast):
    """The FAST design of Panel with the colours of the app.

    The title bars of the accordions and cards are green, as in the sidebar
    (`config.SIDEBAR_BACKGROUND`), and the rows of the tables are white.
    A design only sets what the code has not set, so a title bar that the
    code colours itself keeps its colour.
    """

    # Panel looks up the files of a design under the name of its class
    # (`tsedafast/js/...`), which does not exist for a subclass; point to
    # the files of `Fast` instead.
    _resources = {
        **Fast._resources,
        "js_modules": {
            **Fast._resources["js_modules"],
            "fast-design": f"{CDN_DIST}bundled/fast/js/fast_design.js",
        },
    }

    modifiers = {
        **Fast.modifiers,
        Accordion: {
            **Fast.modifiers[Accordion],
            "header_background": config.SIDEBAR_BACKGROUND,
            "active_header_background": config.SIDEBAR_BACKGROUND,
        },
        Card: {
            "header_background": config.SIDEBAR_BACKGROUND,
            "active_header_background": config.SIDEBAR_BACKGROUND,
        },
        Tabulator: {
            **Fast.modifiers[Tabulator],
            "stylesheets": [Inherit, WHITE_ROWS_CSS],
        },
    }


DEFAULT_PARAMS = {
    "site": "tseda",
    "theme_toggle": False,
    # The default "card" paints the main area with the grey card colour of
    # the FAST design system (#f7f7f7, Panel 1.9 and later); None gives a
    # plain white area.
    "main_layout": None,
    "design": TsedaFast,
}

pn.extension("tabulator")

hv.extension("bokeh")
hv.opts.defaults(
    opts.Scatter(color=config.PLOT_COLOURS[2]),
    opts.Points(color=config.PLOT_COLOURS[2]),
    opts.Histogram(
        fill_color=config.PLOT_COLOURS[0], line_color=config.PLOT_COLOURS[2]
    ),
    opts.Bars(color=config.PLOT_COLOURS[0], line_color=config.PLOT_COLOURS[2]),
    opts.Segments(color=config.PLOT_COLOURS[2]),
    opts.Curve(color=config.PLOT_COLOURS[2]),
    opts.Rectangles(
        fill_color=config.PLOT_COLOURS[0], line_color=config.PLOT_COLOURS[2]
    ),
)


class DataStoreApp(Viewer):
    """Main application class for tseda visualization app.

    Attributes:
        datastore (DataStore): The data store instance for accessing and
        managing data.
        title (str): The title of the application.
        highlight (Highlight): The individuals highlighted in the plots that
        are linked; every page gets this one.
        config_card (ConfigCard | None): The card that saves and loads
        configurations of the selection; every page gets this one. The
        configuration used last is loaded when the app is made, before the
        pages are built. `None` leaves the card out.
        pages (dict): The pages, by title.

    Methods:
        __init__(**params): Builds the pages. Nothing is drawn until a page
        is shown.
        view(): Creates the main application view, including a header selector
        for switching between different pages.

    Use `create_app` to make the app of a browser session from a model.
    """

    datastore: DataStore = param.ClassSelector(class_=DataStore)

    title = param.String(doc="Application title")

    show_map = param.Boolean(
        default=True,
        doc="Show the map on the pages that have one.",
    )

    config_card = param.ClassSelector(
        class_=ConfigCard,
        default=None,
        doc="Card to save and load configurations; None for none.",
    )

    def __init__(self, **params):
        super().__init__(**params)
        t = time.time()
        logger.info("Initialising pages")
        if self.config_card is not None:
            # Before the pages, so that they never draw the other choices.
            self.config_card.load_last()
        inds = self.datastore.selection.individuals
        # One highlight for the whole app: pages that link their plots
        # (iGNN, Trees) show the same individuals.
        self.highlight = Highlight(individual_nodes=individual_nodes(inds))
        self.pages = {
            page.title: page(
                datastore=self.datastore,
                highlight=self.highlight,
                config_card=self.config_card,
                show_map=self.show_map,
            )
            for page in vpages.PAGES
        }
        self.spinner = pn.indicators.LoadingSpinner(
            value=True, width=50, height=50
        )
        logger.info(f"Initialised pages in {time.time() - t:.2f}s")

    def view(self):
        """Creates the main application view. Main application view that
        renders a radio button group on top with links to pages. Each page
        consists of a main content page with plots and sidebars that provide
        user options for configuring plots and outputs.

        Returns:
            pn.template.FastListTemplate: A Panel template containing the
            header selector, sidebar, and main content.
        """
        page_titles = list(self.pages.keys())
        header_selector = pn.widgets.RadioButtonGroup(
            options=page_titles,
            value=page_titles[0],
            name="Select Page",
            button_type="success",
        )

        @pn.depends(header_selector.param.value)
        def get_content(selected_page):
            yield self.spinner
            yield self.pages[selected_page]

        @pn.depends(header_selector.param.value)
        def get_sidebar(selected_page):
            yield self.spinner
            yield self.pages[selected_page].sidebar

        self._template = pn.template.FastListTemplate(
            title=(
                self.datastore.tsm.name[:75] + "..."
                if len(self.datastore.tsm.name) > 75
                else self.datastore.tsm.name
            ),
            header=[header_selector],
            sidebar=get_sidebar,
            main=get_content,
            raw_css=[RAW_CSS],
            **DEFAULT_PARAMS,
        )
        return self._template


def create_app(
    tsm: TSModel,
    title: str = "TSEda Datastore App",
    annotations: pd.DataFrame | None = None,
    show_map: bool = True,
    configs: bool = True,
    accessible: pd.DataFrame | None = None,
) -> DataStoreApp:
    """Build the app of one browser session from a loaded model.

    Every call makes its own tables, selection, highlight and pages, so
    sessions do not see each other's choices. The model is only read, and
    is shared. Serve a function that calls this, not one app object:
    `pn.serve(lambda: create_app(tsm).view())`.

    Args:
        tsm: Model of the preprocessed tree sequence file.
        title: Title of the app.
        annotations: Optional genes or regions to show above the
            statistics plots: a table with the columns `start` and `end`
            and optionally `name`, `strand` and `note`, for example from
            `tseda.compute.read_annotations`.
        show_map: Show the map on the pages that have one (the
            Individuals & sets page and the iGNN page).
        configs: Offer to save and load configurations of the selection
            (a card on the Individuals & sets page), kept in a file next to
            the data file, and open the one used last. `False` starts with
            the sample sets of the data and shows no card.
        accessible: Optional accessible part of the genome, a table with
            the columns `start` and `end`, for example from
            `tseda.compute.read_accessible`. The statistics plots leave
            out the rest.

    Returns:
        A new app; call its `view` for the template to serve.
    """
    individuals_table, sample_sets_table = make_tables(tsm)
    datastore = DataStore(
        tsm=tsm,
        sample_sets_table=sample_sets_table,
        individuals_table=individuals_table,
        annotations=annotations,
        accessible=accessible,
    )
    card = None
    if configs:
        card = ConfigCard(
            selection=datastore.selection,
            store=ConfigStore(tsm.full_path),
            file=file_info(tsm),
        )
    return DataStoreApp(
        datastore=datastore,
        title=title,
        show_map=show_map,
        config_card=card,
    )
