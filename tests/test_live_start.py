"""Boot the sidebar without contacting a user's server or sharing a real tab."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser

WEB = Path(__file__).resolve().parents[1] / "src" / "quehun" / "web"
LOCAL = "http://127.0.0.1:8765/"
FILE = (WEB / "live.html").as_uri() + "?private=not-for-http#private-fragment"


@pytest.fixture
def tab(browser):
    context = browser.new_context(viewport={"width": 320, "height": 500})
    context.set_default_timeout(5000)
    page = context.new_page()
    try:
        yield page
    finally:
        context.close()


def assert_controls_hidden(page):
    for selector in ("#live-panel", "#share", "#upload", "#hand", "#preview", "#band-settings"):
        assert page.locator(selector).is_hidden()


def test_file_only_probes_fixed_loopback_and_replaces_history(tab, base_url):
    # Intercept every HTTP request, including the default port. Serve actual assets
    # from the disposable test port, never the machine's running sidebar.
    requests = []
    scripts = []

    def intercept(route):
        req = route.request
        requests.append((req.url, req.headers.get("referer")))
        if not req.url.startswith(LOCAL):
            return route.abort()
        response = tab.request.get(base_url + req.url.removeprefix(LOCAL))
        route.fulfill(response=response)

    tab.route(re.compile("^https?://"), intercept)
    tab.on("request", lambda r: scripts.append(r.url) if r.resource_type == "script" else None)
    tab.goto("about:blank#start")
    previous = tab.evaluate("history.length")
    tab.goto(FILE, wait_until="commit")
    tab.wait_for_url(LOCAL + "live.html")
    tab.locator('#live-panel[data-status="idle"]').wait_for()
    assert tab.evaluate("history.length") == previous + 1
    assert requests[:2] == [(LOCAL + "crane.svg", None), (LOCAL + "live.html", None)]
    assert all("private" not in url and url.startswith(LOCAL) for url, _ in requests)
    assert scripts and all(url.startswith(LOCAL) for url in scripts)
    assert tab.locator("#share").is_enabled()


def test_file_missing_service_explains_launcher_and_retries_without_loading_js(tab):
    requests = []
    scripts = []

    def offline(route):
        requests.append((route.request.url, route.request.headers.get("referer")))
        route.abort()

    tab.route(re.compile("^https?://"), offline)
    tab.on("request", lambda r: scripts.append(r.url) if r.resource_type == "script" else None)
    tab.goto(FILE)
    tab.locator("#start-links").wait_for()
    assert_controls_hidden(tab)
    assert "live.cmd" in tab.locator("#start-help").inner_text()
    assert tab.locator("#start-local").get_attribute("href") == LOCAL + "live.html"
    tab.locator("#start-retry").click()
    tab.locator("#start-links").wait_for()
    assert requests == [(LOCAL + "crane.svg", None)] * 2
    assert not scripts


def test_expired_file_probe_cannot_redirect_after_recovery_help_appears(tab):
    tab.clock.install()
    pending = []
    tab.route(re.compile("^https?://"), lambda route: pending.append(route))
    tab.goto(FILE, wait_until="domcontentloaded")
    tab.clock.fast_forward(3000)
    tab.locator("#start-links").wait_for()
    assert "超时" in tab.locator("#start-title").inner_text()
    assert_controls_hidden(tab)
    assert [r.request.url for r in pending] == [LOCAL + "crane.svg"]
    pending[0].fulfill(path=WEB / "crane.svg", content_type="image/svg+xml")
    tab.wait_for_load_state("load")
    assert tab.url == FILE
    assert len(pending) == 1


@pytest.mark.parametrize("problem", ["missing", "exception", "timeout"])
def test_module_failure_hides_controls_and_reload_recovers(tab, base_url, problem):
    if problem == "missing":
        tab.route("**/live-plan.js", lambda route: route.abort(), times=1)
    else:
        if problem == "timeout":
            tab.clock.install()
        script = "await new Promise(() => {})" if problem == "timeout" else "throw Error('boot')"
        tab.route(
            "**/live.js",
            lambda route: route.fulfill(content_type="text/javascript", body=script),
            times=1,
        )
    tab.goto(base_url + "live.html", wait_until="domcontentloaded")
    if problem == "timeout":
        assert_controls_hidden(tab)
        tab.clock.fast_forward(10000)
    tab.locator("#start-links").wait_for()
    assert_controls_hidden(tab)
    expected = "启动超时" if problem == "timeout" else "加载失败"
    assert expected in tab.locator("#start-title").inner_text()
    assert tab.locator("#start-local").is_hidden()
    tab.locator("#start-retry").click()
    tab.locator('#live-panel[data-status="idle"]').wait_for()
    assert tab.locator("#share").is_enabled()


def test_no_script_still_offers_recovery_instead_of_inert_buttons(browser, base_url):
    page = browser.new_page(java_script_enabled=False)
    try:
        page.goto(base_url + "live.html")
        assert_controls_hidden(page)
        assert "JavaScript" in page.locator("#start-title").inner_text()
        assert page.locator("#start-retry").is_visible()
    finally:
        page.close()


def test_share_is_already_bound_on_first_click_and_uses_user_activation(tab, base_url):
    tab.add_init_script("""navigator.mediaDevices.getDisplayMedia = async () => {
        window.shared = navigator.userActivation.isActive;
        throw new DOMException('cancelled', 'NotAllowedError');
    }""")
    tab.goto(base_url + "live.html")
    tab.locator("#share").click()
    tab.locator('#live-panel[data-status="error"]').wait_for()
    assert tab.evaluate("window.shared") is True
    assert tab.locator("#start-links").count() == 0
    assert tab.locator("#palette button").count() == 37
    assert tab.locator("#empty-hand").is_visible() and tab.locator("#hand").is_hidden()
    assert tab.locator("#no-preview").is_visible() and tab.locator("#preview").is_hidden()
