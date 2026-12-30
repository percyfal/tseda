"""Tests for the tree balance plot, which needs no datastore."""

import numpy as np
import panel as pn
import pytest
import tskit

import tseda.plots.balance as balance_module
from tseda.plots import BalancePlot, OnewayStatsPlot
from tseda.plots.balance import BALANCE_FIG_TEXT


def two_trees():
    """Four samples; ((0,1),(2,3)) on [0, 5) and (((0,1),2),3) on [5, 10).

    By hand, the first tree has Sackin 8, B1 2, B2 log10(4) and Colless 0,
    and the second has Sackin 9, B1 1.5, B2 0.5268025 and Colless 3.
    """
    tables = tskit.TableCollection(10)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 3, 2, 3):
        tables.nodes.add_row(time=time)
    # 4 = (0, 1), 5 = (2, 3), 6 = (4, 5), 7 = (4, 2), 8 = (7, 3)
    for parent, child, left, right in [
        (4, 0, 0, 10),
        (4, 1, 0, 10),
        (5, 2, 0, 5),
        (5, 3, 0, 5),
        (6, 4, 0, 5),
        (6, 5, 0, 5),
        (7, 4, 5, 10),
        (7, 2, 5, 10),
        (8, 7, 5, 10),
        (8, 3, 5, 10),
    ]:
        tables.edges.add_row(left, right, parent, child)
    tables.sort()
    return tables.tree_sequence()


SETS = {"all": [0, 1, 2, 3], "cherry": [0, 1]}


def count_builds(plot):
    """Count the drawings of a plot from now on."""
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    return builds


@pytest.fixture
def counted_tables(monkeypatch):
    """Count the calls of `balance_tables` made by the plot."""
    calls = []
    original = balance_module.balance_tables

    def counting(ts, sample_sets):
        calls.append(1)
        return original(ts, sample_sets)

    monkeypatch.setattr(balance_module, "balance_tables", counting)
    return calls


@pytest.fixture
def plot():
    return BalancePlot(ts=two_trees(), sample_sets=SETS, window_size=5)


def curves_of(plot):
    return plot.__panel__()[0][0].object


def curve(plot, name):
    layer = next(layer for layer in curves_of(plot) if layer.label == name)
    return layer.dimension_values(1).tolist()


def texts_of(plot):
    return " ".join(
        pane.object
        for pane in plot.__panel__()
        if isinstance(pane, pn.pane.Markdown)
    )


def test_the_curves_hold_the_mean_index_of_each_windows_trees(plot):
    # Hand values of the two trees: Sackin 8 and 9; the cherry has 2.
    assert curve(plot, "all") == [8, 9]
    assert curve(plot, "cherry") == [2, 2]
    assert plot.data().columns.tolist() == ["all", "cherry"]


@pytest.mark.parametrize(
    ("stat", "expected"),
    [("sackin", [8, 9]), ("b1", [2, 1.5]), ("colless", [0, 3])],
)
def test_each_index_is_drawn(plot, stat, expected):
    plot.statistic = stat
    assert curve(plot, "all") == pytest.approx(expected)


def test_a_window_over_both_trees_is_a_mean(plot):
    plot.window_size = 10
    assert curve(plot, "all") == [8.5]


def test_names_label_the_curves():
    plot = BalancePlot(
        ts=two_trees(),
        sample_sets=SETS,
        names={"all": "All four"},
        window_size=5,
    )
    assert plot.data().columns.tolist() == ["All four", "cherry"]


def test_z_transform_shows_z_scores(plot):
    plot.z_transform = True
    assert curve(plot, "all") == pytest.approx([-1, 1])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("statistic", "b1"),
        ("window_size", 10),
        ("z_transform", True),
        ("distribution", "violin"),
        ("height", 250),
        ("title", "Balance"),
    ],
)
def test_a_change_of_each_option_redraws(plot, name, value):
    builds = count_builds(plot)
    setattr(plot, name, value)
    assert len(builds) == 1


def test_several_parameters_are_applied_with_one_redraw(plot):
    builds = count_builds(plot)
    plot.param.update(statistic="b1", window_size=10, z_transform=True)
    assert len(builds) == 1


def test_the_trees_are_computed_again_only_when_they_change(
    counted_tables,
):
    plot = BalancePlot(ts=two_trees(), sample_sets=SETS, window_size=5)
    assert len(counted_tables) == 1
    plot.statistic = "b1"
    plot.window_size = 10
    plot.z_transform = True
    plot.colors = {"all": "red"}
    assert len(counted_tables) == 1
    plot.sample_sets = {"all": [0, 1, 2, 3]}
    assert len(counted_tables) == 2
    plot.ts = two_trees()
    assert len(counted_tables) == 3


def test_a_set_that_is_excluded_is_left_out_without_new_trees(
    counted_tables,
):
    plot = BalancePlot(ts=two_trees(), sample_sets=SETS, window_size=5)
    plot.excluded = ["cherry"]
    assert plot.data().columns.tolist() == ["all"]
    assert curve(plot, "all") == [8, 9]
    assert len(counted_tables) == 2  # the shown sets changed


def test_a_cached_result_follows_a_change_in_a_set(plot):
    assert curve(plot, "cherry") == [2, 2]
    plot.sample_sets = {"all": [0, 1, 2, 3], "cherry": [0, 1, 2]}
    assert curve(plot, "cherry") == [5, 5]


def test_the_order_of_the_sets_follows_a_reordering(plot):
    assert plot.data().columns.tolist() == ["all", "cherry"]
    plot.sample_sets = dict(reversed(list(SETS.items())))
    plot.param.trigger("sample_sets")  # a dict equals one in another order
    assert plot.data().columns.tolist() == ["cherry", "all"]
    assert [layer.label for layer in curves_of(plot) if layer.label] == [
        "cherry",
        "all",
    ]


def test_the_caption_describes_the_index_and_the_defined_share(plot):
    plot.statistic = "colless"
    text = texts_of(plot)
    assert BALANCE_FIG_TEXT["colless"] in text
    assert "all 100%, cherry 100%" in text


def test_the_caption_gives_the_share_where_the_index_is_defined():
    ts = two_trees().decapitate(1.5)  # several roots: B2 undefined
    plot = BalancePlot(
        ts=ts, sample_sets={"all": [0, 1, 2, 3]}, statistic="sackin"
    )
    assert "all 100%" in texts_of(plot)
    plot.statistic = "b2"
    assert "not defined" in texts_of(plot)


def test_an_index_that_is_defined_nowhere_gives_a_message():
    ts = tskit.Tree.generate_star(4, span=10).tree_sequence
    plot = BalancePlot(
        ts=ts, sample_sets={"a": [0, 1, 2, 3]}, statistic="colless"
    )
    assert "**The colless index is not defined" in texts_of(plot)
    plot.statistic = "sackin"
    assert "not defined" not in texts_of(plot)
    assert curve(plot, "a") == [4]


def test_on_the_test_data(ts):
    sets = {
        "a": ts.samples()[:20].tolist(),
        "b": ts.samples()[20:40].tolist(),
    }
    plot = BalancePlot(ts=ts, sample_sets=sets, window_size=100_000)
    assert len(curve(plot, "a")) == plot.data().shape[0]
    assert plot.data().notna().all().all()
    plot.statistic = "colless"  # few trees of the sets are binary
    text = texts_of(plot)
    assert "not defined" not in text
    assert "defined: a 0%, b 3%." in text
    assert plot.data()["a"].isna().all()


def test_the_controls_drive_the_plot(plot):
    controls = plot.controls[0]
    controls.widget("statistic").value = "b1"
    assert curve(plot, "all") == pytest.approx([2, 1.5])
    controls.widget("window_size").value = 10
    assert curve(plot, "all") == pytest.approx([1.75])
    controls.widget("z_transform").value = True
    assert plot.z_transform


def test_the_controls_offer_the_indexes_and_no_mode(plot):
    controls = plot.controls[0]
    assert list(controls.widget("statistic").options) == [
        "sackin",
        "b1",
        "b2",
        "colless",
    ]
    assert "mode" not in controls.parameters


def test_the_same_options_as_the_oneway_plot():
    assert issubclass(BalancePlot, OnewayStatsPlot)
    assert BalancePlot.param.statistic.default == "sackin"


def test_without_input_the_plot_asks_for_it():
    assert "Give a sample set" in texts_of(BalancePlot())
    with pytest.raises(ValueError, match="sample set"):
        BalancePlot().data()


def test_excluding_every_set_gives_a_message(plot):
    plot.excluded = ["all", "cherry"]
    assert "Every sample set is excluded" in texts_of(plot)


def test_two_sets_with_one_name_are_refused():
    with pytest.raises(ValueError, match="name"):
        BalancePlot(
            ts=two_trees(),
            sample_sets=SETS,
            names={"all": "x", "cherry": "x"},
        )


def test_a_set_with_one_sample_has_nothing_to_average():
    plot = BalancePlot(ts=two_trees(), sample_sets={"one": [0]})
    assert np.isnan(plot.data()["one"]).all()
