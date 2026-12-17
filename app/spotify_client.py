"""One user's Spotify authorization. No shared token or on-disk cache."""
import os
import re
import time
from urllib.parse import urlencode

import requests
from fastapi import HTTPException

API = "https://api.spotify.com/v1"
ACCOUNTS = "https://accounts.spotify.com"
ID = re.compile(r"[A-Za-z0-9]{22}")


def configured():
    return all(os.getenv("SPOTIPY_" + key)
               for key in ("CLIENT_ID", "CLIENT_SECRET", "REDIRECT_URI"))


def auth_url(state):
    return ACCOUNTS + "/authorize?" + urlencode({
        "client_id": os.environ["SPOTIPY_CLIENT_ID"],
        "redirect_uri": os.environ["SPOTIPY_REDIRECT_URI"],
        "scope": "playlist-modify-private", "response_type": "code", "state": state,
    })


def call(method, url, **kwargs):
    """Do not retry writes: a timeout can also mean a lost acknowledgement."""
    try:
        response = requests.request(method, url, timeout=(3, 8), allow_redirects=False, **kwargs)
        if response.status_code == 429:
            delay = response.headers.get("Retry-After", "")
            delay = delay if delay.isascii() and delay.isdecimal() and len(delay) <= 6 else "60"
            raise HTTPException(429, f"Spotify is busy. Try again in {delay} seconds.",
                                headers={"Retry-After": delay})
        if response.status_code == 401 or (url.startswith(ACCOUNTS) and response.status_code == 400):
            raise HTTPException(401, "Connect to Spotify again.")
        if response.status_code == 403:
            raise HTTPException(403, "Spotify denied access. Check your app permissions.")
        if 200 <= response.status_code < 300:
            data = response.json()
            if isinstance(data, dict):
                return data
    except (requests.RequestException, ValueError):
        pass
    raise HTTPException(502, "No confirmation from Spotify.")


class SpotifyClient:
    def __init__(self, code):
        self.refresh_token = None
        self.limited_until = 0.0
        self.authorize(grant_type="authorization_code", code=code,
                       redirect_uri=os.environ["SPOTIPY_REDIRECT_URI"])

    def authorize(self, **data):
        info = call("POST", ACCOUNTS + "/api/token", data=data, auth=(
            os.environ["SPOTIPY_CLIENT_ID"], os.environ["SPOTIPY_CLIENT_SECRET"]))
        if not info.get("access_token"):
            raise HTTPException(401, "Connect to Spotify again.")
        self.token = info["access_token"]
        self.refresh_token = info.get("refresh_token", self.refresh_token)
        self.expiry = time.monotonic() + int(info.get("expires_in", 3600)) - 45

    def refresh(self):
        if not self.refresh_token:
            raise HTTPException(401, "Connect to Spotify again.")
        self.authorize(grant_type="refresh_token", refresh_token=self.refresh_token)

    def api(self, method, path, **kwargs):
        wait = self.limited_until - time.monotonic()
        if wait > 0:
            delay = str(max(1, int(wait + 0.999)))
            raise HTTPException(429, f"Spotify is busy. Try again in {delay} seconds.",
                                headers={"Retry-After": delay})

        def send():
            return call(method, API + path, headers={"Authorization": "Bearer " + self.token}, **kwargs)

        try:
            refreshed = time.monotonic() >= self.expiry
            if refreshed:
                self.refresh()
            try:
                return send()
            except HTTPException as exc:
                # An explicit 401 means the resource request was rejected.
                # Never retry an ambiguous response (5xx or lost acknowledgement).
                if exc.status_code != 401 or refreshed:
                    raise
                self.refresh()
                return send()
        except HTTPException as exc:
            if exc.status_code == 429:
                self.limited_until = time.monotonic() + int(exc.headers["Retry-After"])
            raise

    def search(self, phrase):
        data = self.api("GET", "/search", params={
            "q": f'track:"{phrase}"', "type": "track", "limit": 10})
        items = (data.get("tracks") or {}).get("items")
        if not isinstance(items, list):
            raise HTTPException(502, "Spotify returned an incomplete search.")
        return items

    def create(self, title):
        playlist = self.api("POST", "/me/playlists", json={"name": title, "public": False})
        playlist_id = playlist.get("id")
        if not isinstance(playlist_id, str) or not ID.fullmatch(playlist_id):
            raise HTTPException(502, "Check your Spotify library before trying again.")
        return playlist_id

    def add(self, playlist_id, ids):
        # A search is bounded to 24 words, within Spotify's 100-item batch.
        result = self.api("POST", f"/playlists/{playlist_id}/items",
                          json={"uris": ["spotify:track:" + item for item in ids]})
        return bool(result.get("snapshot_id"))
