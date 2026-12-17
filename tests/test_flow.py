"""No network or Spotify account required."""
import os
import unittest
from unittest.mock import patch, Mock
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
from app.main import COOKIE, app, sessions

ENV = {"SPOTIPY_CLIENT_ID": "fixture", "SPOTIPY_CLIENT_SECRET": "dummy",
       "SPOTIPY_REDIRECT_URI": "http://127.0.0.1:8000/callback"}
FIRST, OTHER, LAST = ("a"*22, "b"*22, "c"*22)
PLAYLIST = "d"*22


def spotify(method, url, **kwargs):
    status = 200
    data = {}
    if url.endswith("/api/token"):
        data = {"access_token": "fixture-token", "refresh_token": "fixture-refresh"}
    elif url.endswith("/search"):
        assert kwargs["params"]["limit"] == 10
        phrase = kwargs["params"]["q"].split('"')[1]
        songs = {"blue sky": [(FIRST, "Blue Sky"), (FIRST, "Blue Sky"), (OTHER, "Blue Sky (Live)")],
                 "luna": [(LAST, "Luna")], "art": [(LAST, "Heart")]}
        data = {"tracks": {"items": [
            {"id": tid, "name": title, "artists": [{"name": "<i>Fixture</i>"}]}
            for tid, title in songs.get(phrase, [])]}}
    elif url.endswith("/me/playlists"):
        assert method == "POST" and kwargs["json"]["public"] is False
        data = {"id": PLAYLIST}
    elif url.endswith(f"/{PLAYLIST}/items"):
        assert method == "POST"
        data = {"snapshot_id": "ok"}
    else:
        raise AssertionError("Unexpected request")
    return Mock(status_code=status, json=lambda: data)


def state(client):
    location = client.get("/login", follow_redirects=False).headers["location"]
    return parse_qs(urlsplit(location).query)["state"][0]


class Flow(unittest.TestCase):
    def setUp(self):
        sessions.clear()
        env = patch.dict(os.environ, ENV)
        env.start()
        self.addCleanup(env.stop)
        api = patch("app.spotify_client.requests.request", side_effect=spotify)
        self.calls = api.start()
        self.addCleanup(api.stop)
        self.client = TestClient(app)
        self.state = state(self.client)
        self.assertEqual(self.client.get("/callback", params={"code": "ok", "state": self.state}).status_code, 200)

    def generate(self, text="the blue sky, Luna!"):
        return self.client.post("/generate-playlist", data={"text": text})

    def selection(self):
        return {"preview": self.generate().json()["preview"], "tracks": [OTHER, LAST],
                "title": "My mix", "candidate": 0}

    def test_isolation_and_single_use(self):
        other = TestClient(app)
        self.assertFalse(other.get("/auth-status").json()["authenticated"])
        self.assertEqual(other.post("/generate-playlist", data={"text": "Hello"}).status_code, 401)
        self.assertEqual(self.client.get("/callback", params={"state": self.state, "code": "x"}).status_code, 400)
        self.assertEqual(other.get("/callback?state=wrong&code=x").status_code, 400)
        self.client.post("/logout")
        self.assertFalse(self.client.get("/auth-status").json()["authenticated"])

    def test_privacy_notice_is_available_before_login(self):
        self.calls.reset_mock()
        with patch("app.main.PARAPHRASE_PROVIDER", "openai"):
            signed_out = TestClient(app).get("/")
        self.assertEqual(signed_out.status_code, 200)
        self.assertEqual(signed_out.headers["cache-control"], "no-store")
        self.assertIn('href="#privacy"', signed_out.text)
        self.assertIn('id="privacy"', signed_out.text)
        self.assertIn("https://www.spotify.com/account/apps/", signed_out.text)
        self.assertIn("openai", signed_out.text)
        self.calls.assert_not_called()

    def test_disconnect_invalidates_old_cookie_and_preview(self):
        payload = self.selection()
        old = self.client.cookies.get(COOKIE)
        self.assertIn(old, sessions)
        self.calls.reset_mock()
        response = self.client.post("/logout", follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        self.assertIn("Max-Age=0", response.headers["set-cookie"])
        self.assertIsNone(self.client.cookies.get(COOKIE))
        self.assertNotIn(old, sessions)
        with TestClient(app, cookies={COOKIE: old}) as replay:
            self.assertFalse(replay.get("/auth-status").json()["authenticated"])
            self.assertEqual(replay.post("/generate-playlist", data={"text": "Luna"}).status_code, 401)
            self.assertEqual(replay.post("/create-playlist", json=payload).status_code, 401)
        self.calls.assert_not_called()

    def test_gaps_dedup_and_boundaries(self):
        candidate = self.generate().json()["playlist_candidates"][0]
        self.assertEqual(candidate["coverage"], 0.75)
        self.assertEqual([g["indices"] for g in candidate["playlist"]], [[1, 2], [3]])
        self.assertEqual(len(candidate["playlist"][0]["songs"]), 2)
        self.assertEqual(self.generate("art").json()["playlist_candidates"][0]["playlist"], [])
        self.assertEqual(self.generate("?!").status_code, 422)
        self.assertEqual(self.generate("ok " * 25).status_code, 422)

    def test_order_and_replay(self):
        payload = self.selection()
        self.calls.reset_mock()
        for _ in range(2):
            result = self.client.post("/create-playlist", json=payload)
            self.assertTrue(result.json()["complete"])
        self.assertEqual(self.calls.call_count, 2)
        self.assertEqual(self.calls.call_args.kwargs["json"]["uris"],
                         ["spotify:track:" + OTHER, "spotify:track:" + LAST])

    def test_bad_or_stale_selection(self):
        payload = self.selection()
        self.assertEqual(self.client.post("/create-playlist", json=dict(payload, tracks=[LAST, FIRST])).status_code, 422)
        self.generate("luna")
        self.assertEqual(self.client.post("/create-playlist", json=payload).status_code, 409)

    def test_partial_write(self):
        payload = self.selection()
        self.calls.side_effect = [Mock(status_code=201, json=lambda: {"id": PLAYLIST}), Mock(status_code=503)]
        for _ in range(2):
            saved = self.client.post("/create-playlist", json=payload).json()
            self.assertFalse(saved["complete"])
            self.assertTrue(saved["playlist_url"].endswith(PLAYLIST))

    def test_retry_after_and_expired_login(self):
        self.calls.side_effect = [Mock(status_code=429, headers={"Retry-After": "7"}), Mock(status_code=401)]
        response = self.generate()
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], "7")
        self.assertEqual(self.generate().status_code, 429)
        self.assertEqual(self.calls.call_count, 2)
        current = next(iter(sessions.values()))
        current.client.limited_until = 0
        current.client.refresh_token = None
        self.assertEqual(self.generate().status_code, 401)
        self.assertFalse(self.client.get("/auth-status").json()["authenticated"])

    def test_refresh(self):
        next(iter(sessions.values())).client.expiry = 0
        self.assertEqual(self.generate("Luna").status_code, 200)
        self.assertEqual(self.calls.call_args_list[-2].kwargs["data"]["grant_type"], "refresh_token")

    def test_partial_search_is_labeled(self):
        text = " ".join(str(n) for n in range(24))
        self.calls.reset_mock()
        self.assertTrue(self.generate(text).json()["truncated"])
        self.assertEqual(self.calls.call_count, 40)

    def test_repeated_phrases_and_variants_share_cache(self):
        with patch("app.main.generate_paraphrases", return_value=["Luna"]) as provider:
            self.calls.reset_mock()
            self.generate("Luna Luna")
            self.assertFalse(provider.called)
            response = self.client.post("/generate-playlist", data={"text": "Luna Luna", "variants": "true"})
            self.assertEqual(len(response.json()["playlist_candidates"]), 2)
            self.assertEqual(self.calls.call_count, 4)

    def test_uncertain_post_not_replayed(self):
        payload = self.selection()
        self.calls.reset_mock()
        self.calls.side_effect = [Mock(status_code=502)]
        self.assertEqual(self.client.post("/create-playlist", json=payload).status_code, 502)
        self.assertEqual(self.client.post("/create-playlist", json=payload).status_code, 409)
        self.assertEqual(self.calls.call_count, 1)

    def test_retry_items_only_after_known_rate_limit(self):
        payload = self.selection()
        self.calls.reset_mock()
        self.calls.side_effect = [
            Mock(status_code=201, json=lambda: {"id": PLAYLIST}),
            Mock(status_code=429, headers={"Retry-After": "7"}),
            Mock(status_code=201, json=lambda: {"snapshot_id": "fixed"}),
        ]
        pending = self.client.post("/create-playlist", json=payload).json()
        self.assertEqual(pending["retry_after"], 7)
        repeat = self.client.post("/create-playlist", json=payload).json()
        self.assertIn("retry_after", repeat)
        self.assertEqual(self.calls.call_count, 2)
        self.assertEqual(self.client.post("/create-playlist",
                         json=dict(payload, title="New title")).status_code, 409)
        next(iter(sessions.values())).client.limited_until = 0
        done = self.client.post("/create-playlist", json=payload).json()
        self.assertTrue(done["complete"])
        self.assertEqual(done["playlist_url"], pending["playlist_url"])
        self.assertEqual(self.calls.call_count, 3)
        self.assertEqual(self.calls.call_args_list[1], self.calls.call_args_list[2])

    def test_401_refreshes_once_and_repeats_rejected_request(self):
        payload = self.selection()
        self.calls.reset_mock()
        self.calls.side_effect = [
            Mock(status_code=401),
            Mock(status_code=200, json=lambda: {"access_token": "renewed"}),
            Mock(status_code=201, json=lambda: {"id": PLAYLIST}),
            Mock(status_code=201, json=lambda: {"snapshot_id": "ok"}),
        ]
        self.assertTrue(self.client.post("/create-playlist", json=payload).json()["complete"])
        rejected, refresh, replay, add = self.calls.call_args_list
        self.assertEqual(rejected.args, replay.args)
        self.assertEqual(refresh.kwargs["data"]["grant_type"], "refresh_token")
        self.assertEqual(add.kwargs["headers"]["Authorization"], "Bearer renewed")
