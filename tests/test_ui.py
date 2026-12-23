import socket
import time

import pandas as pd
import panel as pn
import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect

from tseda import app, config
from tseda.plots import OnewayStatsPlot

CLICKS = 2


def click_until(button, condition, attempts=3):
    """Click a button until the server has reacted to it.

    A click made while the server still draws the page after the previous
    change can be lost. The buttons used with this one can be clicked again
    without harm. See `retry_until` for the rest.
    """
    retry_until(button.click, condition, attempts)


def retry_until(action, condition, attempts=3):
    """Repeat a browser action until the server has reacted to it.

    An event sent while the server still draws the page after the previous
    change can be lost, whether it is a click or a choice in a select. The
    action must be harmless to repeat. Before a new attempt the condition
    is checked once more, because an action that was only slow may have been
    handled by now and a control can be disabled after it has done its work.
    """
    for attempt in range(attempts):
        if attempt > 0 and condition():
            return
        action()
        try:
            wait_until(condition, timeout=5.0)
            return
        except AssertionError:
            if attempt == attempts - 1:
                raise


def wait_until(condition, timeout=15.0):
    """Wait until the server thread has made `condition` true."""
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, "the server did not react in time"
        time.sleep(0.1)


def serve_sessions(tsm, port):
    """Serve the app with one app per browser session.

    Returns the list that collects the apps in the order the sessions
    connect, so that a test can look at the data of a session.
    """
    sessions = []

    def session():
        component = app.create_app(tsm)
        sessions.append(component)
        return component.view()

    pn.serve(session, port=port, threaded=True, show=False)
    wait_for_server(port)
    return sessions


def wait_for_server(port, timeout=60.0):
    """Wait until the server accepts connections on the port.

    A request for the page would start a session, so only connect.
    """
    deadline = time.time() + timeout
    while True:
        try:
            socket.create_connection(("localhost", port), timeout=2).close()
            return
        except OSError:
            assert time.time() < deadline, "the server did not start"
            time.sleep(0.5)


def test_component(page, port, tsm):
    url = f"http://localhost:{port}"
    sessions = serve_sessions(tsm, port)
    page.goto(url)
    wait_until(lambda: len(sessions) == 1)
    ds = sessions[0].datastore

    page.set_viewport_size({"width": 1920, "height": 1080})

    page.get_by_role("button", name="Individuals & sets").click()
    time.sleep(10)
    expect(page.get_by_text("Geomap").nth(0)).to_be_visible()
    expect(page.get_by_text("Original population").nth(0)).to_be_visible()
    expect(page.get_by_text("Create new sample set").nth(0)).to_be_visible()

    # A new sample set shows up in the sample sets table.
    page.get_by_label("Create new sample set").first.fill("ui_new_set")
    # The browser sends the typed text a moment after the key strokes; a
    # person is slower to reach the button than this script is.
    time.sleep(1)
    page.get_by_role("button", name="Create").first.click()
    time.sleep(5)
    # (The name is also an option of the select for removals: not visible.)
    new_cell = page.locator(".tabulator-cell", has_text="ui_new_set")
    expect(new_cell.first).to_be_visible()

    # A cell of the table can be edited, and a taken name is refused.
    names = page.locator(".tabulator-cell[tabulator-field='name']")
    names.first.dblclick()
    page.keyboard.press("Control+A")
    page.keyboard.type("renamed_in_ui")
    page.keyboard.press("Enter")
    time.sleep(3)
    # (The name is also an option of the selects of the controls: hidden.)
    renamed_cell = page.locator(".tabulator-cell", has_text="renamed_in_ui")
    expect(renamed_cell.first).to_be_visible()
    names.nth(1).dblclick()
    page.keyboard.press("Control+A")
    page.keyboard.type("renamed_in_ui")
    page.keyboard.press("Enter")
    time.sleep(3)
    expect(page.get_by_text("already in use").nth(0)).to_be_visible()

    # The controls change the selection; there is no Refresh button.
    expect(page.get_by_role("button", name="Refresh")).to_have_count(0)
    # The sets are offered by name; the first one was renamed above, and the
    # population with id 1 is the second row of the table.
    ds_names = ds.selection.names()
    page.get_by_label("Original population", exact=True).select_option(
        label=ds_names[1]
    )
    page.get_by_label("New sample set", exact=True).select_option(
        label="renamed_in_ui"
    )
    individuals = ds.individuals_table
    wait_until(
        lambda: (
            (
                individuals.population_from.value,
                individuals.sample_set_to.value,
            )
            == (1, 0)
        )
    )
    page.get_by_role("button", name="Reassign").click()
    wait_until(lambda: ds.selection.description.reassignments == {1: 0})
    # The table is drawn again: wait for it before the next click, which
    # would otherwise be lost while the page is redrawn.
    set_names = page.locator(
        ".tabulator-cell[tabulator-field='name_sample_set']"
    )
    expect(set_names.first).to_have_text("renamed_in_ui")
    click_until(
        page.get_by_role("button", name="Restore"),
        lambda: ds.selection.description.reassignments == {},
    )
    expect(set_names.first).to_have_text("CHB")

    # Cells of the individuals table go to the selection.
    table = page.locator(
        ".tabulator", has=page.locator("[tabulator-field='name_individual']")
    ).first
    cell = table.locator(".tabulator-cell[tabulator-field='sample_set_id']")
    cell.first.dblclick()
    page.keyboard.press("Control+A")
    page.keyboard.type("2")
    page.keyboard.press("Enter")
    wait_until(lambda: ds.selection.description.assignments == {0: 2})
    expect(cell.first).to_have_text("2")
    cell.nth(1).dblclick()
    page.keyboard.press("Control+A")
    page.keyboard.type("99")
    page.keyboard.press("Enter")
    expect(page.get_by_text("Sample set 99 has no row").nth(0)).to_be_visible()
    expect(cell.nth(1)).to_have_text("1")
    ticks = table.locator(".tabulator-cell[tabulator-field='selected']")
    ticks.nth(2).dblclick()
    page.locator(".tabulator-edit-list-item").filter(has_text="false").click()
    wait_until(lambda: ds.selection.description.overrides == {2: False})
    click_until(
        page.get_by_role("button", name="Clear manual choices"),
        lambda: ds.selection.description.overrides == {},
    )

    # An added set can be removed again; its individuals go back.
    (added_id,) = ds.selection.description.added_sets
    cell.first.dblclick()
    page.keyboard.press("Control+A")
    page.keyboard.type(str(added_id))
    page.keyboard.press("Enter")
    wait_until(lambda: ds.selection.description.assignments == {0: added_id})
    removal = page.get_by_label("Remove sample set")
    retry_until(
        lambda: removal.select_option(label=f"ui_new_set ({added_id})"),
        lambda: (
            ds.sample_sets_table.remove_sample_set_select.value == added_id
        ),
    )
    click_until(
        page.get_by_role("button", name="Remove", exact=True),
        lambda: ds.selection.description.added_sets == {},
    )
    assert ds.selection.description.assignments == {}
    expect(cell.first).to_have_text("1")

    page.get_by_role("button", name="Structure").click()
    time.sleep(10)
    expect(page.get_by_text("GNN cluster plot").nth(0)).to_be_visible()
    expect(page.get_by_text("Structure").nth(0)).to_be_visible()

    page.get_by_role("button", name="iGNN").click()
    time.sleep(10)
    expect(
        page.get_by_text("Sample sets table quick view").nth(0)
    ).to_be_visible()

    page.get_by_role("button", name="Statistics").click()
    time.sleep(10)
    expect(
        page.get_by_text("Oneway statistics plotting options").nth(0)
    ).to_be_visible()

    page.get_by_role("button", name="Trees").click()
    time.sleep(10)
    expect(page.get_by_text("Tree plotting options").nth(0)).to_be_visible()


def open_individuals_page(page, url):
    """Open the app in a browser page and go to the individuals page."""
    page.goto(url)
    page.set_viewport_size({"width": 1920, "height": 1080})
    page.get_by_role("button", name="Individuals & sets").click()
    expect(page.get_by_text("Create new sample set").nth(0)).to_be_visible()


def test_a_name_typed_slowly_is_kept_and_can_be_created(page, port, tsm):
    # Every key stroke is sent to the server. The input must keep its
    # focus and the characters typed meanwhile, however fast one types.
    sessions = serve_sessions(tsm, port)
    open_individuals_page(page, f"http://localhost:{port}")
    wait_until(lambda: len(sessions) == 1)
    ds = sessions[0].datastore
    name = "a_rather_long_set_name_0123456789"

    box = page.get_by_label("Create new sample set").first
    box.click()
    page.keyboard.type(name, delay=30)
    table = ds.sample_sets_table
    wait_until(lambda: table.create_sample_set_textinput == name)
    page.get_by_role("button", name="Create").first.click(delay=100)

    def added_names():
        return [n for n, _ in ds.selection.description.added_sets.values()]

    wait_until(lambda: added_names() == [name])
    expect(box).to_have_value("")


def test_sessions_do_not_share_their_choices(page, browser, port, tsm):
    url = f"http://localhost:{port}"
    sessions = serve_sessions(tsm, port)
    open_individuals_page(page, url)
    other_page = browser.new_context().new_page()
    open_individuals_page(other_page, url)
    wait_until(lambda: len(sessions) == 2)
    first, second = (component.datastore for component in sessions)

    page.get_by_label("Create new sample set").first.fill("only_here")
    time.sleep(1)
    page.get_by_role("button", name="Create").first.click()
    wait_until(lambda: first.selection.description.added_sets != {})

    new_cell = ".tabulator-cell"
    expect(page.locator(new_cell, has_text="only_here").first).to_be_visible()
    assert second.selection.description.added_sets == {}
    assert second.selection.version == 0
    time.sleep(2)
    assert other_page.locator(new_cell, has_text="only_here").count() == 0


def test_the_colour_editor_shows_only_the_colour(page, port, tsm):
    # The list editor of Tabulator puts the label of the current colour,
    # which is HTML, in a text box. Only the colour must be seen, and the
    # text of the name editor must stay visible.
    sessions = serve_sessions(tsm, port)
    open_individuals_page(page, f"http://localhost:{port}")
    wait_until(lambda: len(sessions) == 1)

    colours = page.locator(".tabulator-cell[tabulator-field='color']")
    colours.first.dblclick()
    box = page.locator(".tabulator-cell.tabulator-editing input").first
    # `expect` looks the box up again until the check holds, so a table
    # that is drawn again under the test does not fail it.
    expect(box).to_be_visible()
    expect(box).to_have_css("color", "rgba(0, 0, 0, 0)")
    swatches = page.locator(".tabulator-edit-list-item")
    expect(swatches.first).to_be_visible()
    # Choosing a swatch changes the colour of the sample set of the row.
    ds = sessions[0].datastore
    first_set = int(ds.sample_sets_table.table.index[0])
    chosen = config.COLORS[3]
    assert ds.selection.sample_sets.color[first_set] != chosen

    def choose_swatch():
        # The table can be drawn again while the list is open, which
        # detaches the list; then open the editor again.
        try:
            swatches.nth(3).click(timeout=3000)
        except PlaywrightTimeoutError:
            page.keyboard.press("Escape")
            colours.first.dblclick()

    retry_until(
        choose_swatch,
        lambda: ds.selection.sample_sets.color[first_set] == chosen,
        attempts=5,
    )

    names = page.locator(".tabulator-cell[tabulator-field='name']")

    def open_name_editor():
        # The table can be drawn again after the colour was chosen, which
        # closes the editor; then open it again.
        names.first.dblclick()

    box = page.locator(".tabulator-cell.tabulator-editing input").first

    def name_editor_shows_its_text():
        # One evaluation on the element, so that the table cannot be drawn
        # again between finding the text box and reading its colour. (The
        # table is in a shadow root, so `document.querySelector` is no use.)
        try:
            colour = box.evaluate(
                "e => getComputedStyle(e).color", timeout=1000
            )
        except PlaywrightError:
            return False
        return colour != "rgba(0, 0, 0, 0)"

    retry_until(open_name_editor, name_editor_shows_its_text, attempts=5)
    page.keyboard.press("Escape")


FRAMES = """() => {
    const frames = [];
    const walk = (view) => {
        if (view.frame) {
            // The frame is in the coordinates of its plot; add the place of
            // the plot in the page.
            const left = view.el.getBoundingClientRect().left;
            const box = view.frame.bbox;
            frames.push([left + box.x0, left + box.x1]);
        }
        (view.child_views || []).forEach(walk);
    };
    Object.values(Bokeh.index.roots || Bokeh.index).forEach(walk);
    return frames;
}"""


def test_the_gene_track_lines_up_with_the_curves(page, port, ts):
    # The track has no y axis and its own toolbar; the borders are made
    # equal and the legend of the curves is below them, so that a position
    # on the track is above the same position on the curves.
    genes = pd.DataFrame(
        {"start": [0, 100, 200], "end": [150, 300, 250], "name": list("abc")}
    )
    samples = ts.samples().tolist()
    half = len(samples) // 2

    def view():
        return OnewayStatsPlot(
            ts=ts,
            sample_sets={
                "first": samples[:half],
                "a_longer_name": samples[half:],
            },
            window_size=100_000,
            annotations=genes,
        ).__panel__()

    pn.serve(view, port=port, threaded=True, show=False)
    wait_for_server(port)
    page.set_viewport_size({"width": 1400, "height": 900})
    page.goto(f"http://localhost:{port}")
    expect(page.locator("canvas").first).to_be_visible()

    def frames():
        return page.evaluate(FRAMES)

    # The track is the first frame, the curves the second.
    wait_until(lambda: len(frames()) >= 3)
    track, curves = frames()[:2]
    assert track[0] == pytest.approx(curves[0], abs=1)
    assert track[1] == pytest.approx(curves[1], abs=1)


def test_the_curves_have_the_same_width_for_any_number_of_sample_sets(
    page, port, ts
):
    # The panel beside the curves has a fixed width, so a position is at
    # the same place in plots with few and with many sample sets.
    samples = ts.samples().tolist()
    chunks = 6

    def plot(count):
        size = len(samples) // count
        sets = {
            f"s{i}": samples[i * size : (i + 1) * size] for i in range(count)
        }
        return OnewayStatsPlot(
            ts=ts, sample_sets=sets, window_size=100_000
        ).__panel__()

    def view():
        return pn.Column(plot(2), plot(chunks), sizing_mode="stretch_width")

    pn.serve(view, port=port, threaded=True, show=False)
    wait_for_server(port)
    page.set_viewport_size({"width": 1400, "height": 1200})
    page.goto(f"http://localhost:{port}")
    expect(page.locator("canvas").first).to_be_visible()

    def frames():
        return page.evaluate(FRAMES)

    # The frames are those of curves and boxes of the first plot, then of
    # the second.
    wait_until(lambda: len(frames()) >= 4)
    first, _, second, _ = frames()[:4]
    assert first[0] == pytest.approx(second[0], abs=1)
    assert first[1] == pytest.approx(second[1], abs=1)
