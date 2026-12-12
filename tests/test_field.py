"""Only synthetic post-game results in fresh browser contexts. No account or remote requests."""

import csv
import io
import re

import pytest

pytestmark = pytest.mark.browser


@pytest.fixture
def field(browser, base_url):
    context = browser.new_context(viewport={"width": 1280, "height": 840})
    errors, unwanted = [], []
    page = context.new_page()
    page.set_default_timeout(4500)
    page.on("pageerror", lambda error: errors.append(str(error)))

    def local_files(route):
        request = route.request
        if request.method != "GET" or not request.url.startswith(base_url) or "/api/" in request.url:
            unwanted.append((request.method, request.url))
            route.abort()
        else:
            route.continue_()

    context.route("**/*", local_files)
    page.goto(base_url + "field.html")
    yield page
    context.close()
    assert not unwanted, "Independent results must never be sent to any API"
    assert not errors


def stored(page):
    return page.evaluate("JSON.parse(localStorage.getItem('min.field.v1') || '[]')")


def configure(page):
    page.locator("#stars").select_option("2")
    page.locator("#room").select_option("金之间")
    page.locator("#length").select_option("半庄")


def result(page, place, score, pt=""):
    page.locator("#place").select_option(str(place))
    page.locator("#score").fill(str(score))
    page.locator("#pt").fill(str(pt))
    page.locator("#save").click()


def test_manual_record_is_local_and_distinguishes_missing_pt_from_zero(field):
    page = field
    assert page.locator("#rank").input_value() == "雀杰"
    assert not page.locator("#stars").input_value()
    assert not page.locator("#room").input_value()
    assert page.locator("#export").is_disabled()
    configure(page)
    result(page, 4, -200, -140)
    page.locator("#save").click()
    assert len(stored(page)) == 1
    result(page, 2, 29000)
    result(page, 3, 30000, 0)
    result(page, 1, 45000, 115)
    page.reload()
    assert page.locator("#room").input_value() == "金之间"
    assert page.locator("#stars").input_value() == "2"
    assert sorted((row["place"], row["pt"]) for row in stored(page)) == [
        (1, 115),
        (2, None),
        (3, 0),
        (4, -140),
    ]
    group = page.locator("#groups tbody tr")
    assert group.count() == 1
    text = group.inner_text().replace("−", "-")
    assert re.search(r"25(?:\.0+)?\s*%", text) and "-8.3" in text
    with page.expect_download() as download:
        page.locator("#export").click()
    raw = download.value.path().read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    assert len(rows) == 5
    assert all(len(row) == len(rows[0]) for row in rows)
    assert any("-200" in row and "-140" in row for row in rows)
    assert any("29000" in row and "" in row for row in rows)
    assert any("30000" in row and "0" in row for row in rows)


def test_groups_separate_profile_and_length_and_delete_with_confirmation(field):
    page = field
    configure(page)
    result(page, 2, 27000)
    for key, choice in (("length", "东风"), ("stars", "1"), ("room", "银之间"), ("rank", "雀士")):
        page.locator(f"#{key}").select_option(choice)
        result(page, 3, 20000, -10)
    groups = page.locator("#groups tbody tr")
    assert groups.count() == 5
    delete = page.locator("#history tbody tr button").first
    delete.click()
    page.locator("#cancel-delete").click()
    assert len(stored(page)) == 5
    delete.click()
    page.locator("#confirm-delete").click()
    page.reload()
    assert len(stored(page)) == groups.count() == 4
    assert page.locator("#history tbody tr").count() == 4


def test_phone_and_invalid_data(field):
    page = field
    page.set_viewport_size({"width": 360, "height": 740})
    configure(page)
    result(page, 2, "", 45)
    result(page, 2, 25600, "1.3")
    assert stored(page) == []
    result(page, 4, 0, 0)
    assert len(stored(page)) == 1
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#history tbody tr button").click()
    page.locator("#confirm-delete").click()
    assert stored(page) == []
    assert page.locator("#export").is_disabled()
