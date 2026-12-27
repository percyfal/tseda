from . import (
    coalescence,
    ignn,
    individuals,
    overview,
    stats,
    structure,
    topologies,
    trees,
)

PAGES = [
    overview.OverviewPage,
    individuals.IndividualsPage,
    structure.StructurePage,
    ignn.IGNNPage,
    stats.StatsPage,
    coalescence.CoalescencePage,
    topologies.TopologiesPage,
    trees.TreesPage,
]

PAGES_MAP = {page.key: page for page in PAGES}
PAGES_BY_TITLE = {page.title: page for page in PAGES}
