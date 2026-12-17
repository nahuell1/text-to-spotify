"""Run locally with Chromium. Only the loopback FastAPI server is reachable."""
import os
from threading import Thread
import time
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import uvicorn
from playwright.sync_api import sync_playwright, expect

from test_flow import app, ENV, spotify, LAST, OTHER


def exercise(browser, base, width, cooldown=False):
    page = browser.new_page(viewport={"width": width, "height": 850})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def intercept(route):
        url = urlsplit(route.request.url)
        if url.hostname == "127.0.0.1":
            route.continue_()
        else:
            route.abort()

    page.route("**/*", intercept)
    page.goto(base)
    page.get_by_role("link", name="Privacy", exact=True).click()
    expect(page).to_have_url(base + "/#privacy")
    expect(page.get_by_role("heading", name="Privacy", exact=True)).to_be_visible()
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.fill("#message", "the blue sky Luna")
    page.click("#connect")

    expect(page.locator("#message")).to_have_value("the blue sky Luna")
    page.click("#find")
    expect(page.locator("#summary")).to_contain_text("3/4")
    assert not page.locator(".track i").count()
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.locator(".track select").first.select_option("")
    expect(page.locator("#summary")).to_contain_text("1/4")
    page.locator(".track select").first.select_option(OTHER)
    page.click("#create")
    if cooldown:
        expect(page.locator("#result")).to_contain_text("Spotify asked us to wait")
        expect(page.locator("#resume")).to_have_text("Add tracks to existing playlist")
        page.locator("#resume").click()
    expect(page.locator("#result")).to_contain_text("Private playlist created")
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.fill("#message", "art")
    expect(page.locator("#preview")).to_be_hidden()
    page.click("#find")
    expect(page.locator("#summary")).to_contain_text("No matching")
    page.get_by_role("button", name="Disconnect", exact=True).click()
    expect(page.get_by_role("link", name="Connect to Spotify")).to_be_visible()
    expect(page.locator("#preview")).to_be_hidden()
    assert not page.request.get(base + "/auth-status").json()["authenticated"]
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    writes_attempted = 0

    def simulate(method, url, **kwargs):
        global writes_attempted
        if url.endswith("/items"):
            writes_attempted += 1
            if writes_attempted == 1:
                return Mock(status_code=429, headers={"Retry-After": "1"})
        return spotify(method, url, **kwargs)

    with patch.dict(os.environ, ENV), patch(
        "app.main.auth_url", side_effect=lambda state: "/callback?code=test&state=" + state
    ), patch("app.spotify_client.requests.request", side_effect=simulate) as api:
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, access_log=False))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            with sync_playwright() as driver:
                browser = driver.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
                for width in (360, 1280):
                    exercise(browser, "http://127.0.0.1:" + str(port), width, cooldown=width == 360)
                    print("PASS", width)
                browser.close()
            writes = [c.kwargs["json"]["uris"] for c in api.call_args_list if c.args[1].endswith("/items")]
            assert writes == [["spotify:track:" + OTHER, "spotify:track:" + LAST]] * 3
            assert len([c for c in api.call_args_list if c.args[1].endswith("/me/playlists")]) == 2
        finally:
            server.should_exit = True
            thread.join(timeout=5)
