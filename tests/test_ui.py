import time

import panel as pn
from playwright.sync_api import expect

from tseda import app, datastore

CLICKS = 2


def click_until(button, condition, attempts=3):
    """Click a button until the server has reacted to it.

    A click made while the server still draws the page after the previous
    change can be lost. The buttons used with this one can be clicked again
    without harm.
    """
    for attempt in range(attempts):
        button.click()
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


def test_component(page, port, ds):
    url = f"http://localhost:{port}"
    component = app.DataStoreApp(
        datastore=ds,
        title="TSEda Datastore App",
        views=[datastore.IndividualsTable],
    )

    _ = pn.serve(component.view, port=port, threaded=True, show=False)
    time.sleep(20)
    page.goto(url)

    page.set_viewport_size({"width": 1920, "height": 1080})

    page.get_by_role("button", name="Individuals & sets").click()
    time.sleep(10)
    expect(page.get_by_text("Geomap").nth(0)).to_be_visible()
    expect(page.get_by_text("Original population ID").nth(0)).to_be_visible()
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
    expect(page.get_by_text("renamed_in_ui").nth(0)).to_be_visible()
    names.nth(1).dblclick()
    page.keyboard.press("Control+A")
    page.keyboard.type("renamed_in_ui")
    page.keyboard.press("Enter")
    time.sleep(3)
    expect(page.get_by_text("already in use").nth(0)).to_be_visible()

    # The controls change the selection; there is no Refresh button.
    expect(page.get_by_role("button", name="Refresh")).to_have_count(0)
    page.get_by_label("Original population ID").select_option(label="1")
    page.get_by_label("New sample set ID").select_option(label="0")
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
    page.get_by_label("Remove sample set").select_option(
        label=f"ui_new_set ({added_id})"
    )
    wait_until(
        lambda: ds.sample_sets_table.remove_sample_set_select.value == added_id
    )
    page.get_by_role("button", name="Remove", exact=True).click()
    wait_until(lambda: ds.selection.description.added_sets == {})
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
