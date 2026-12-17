"""Single-worker FastAPI app. OAuth credentials stay on the server."""
import os
import secrets
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Optional

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from .matching import candidates, words
from .paraphrase import PARAPHRASE_PROVIDER, generate_paraphrases
from .spotify_client import SpotifyClient, auth_url, configured

app = FastAPI(title="Text to Spotify Playlist Generator", docs_url="/api/docs",
              redoc_url="/api/redoc", openapi_url="/api/openapi.json")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")
COOKIE = "tts_session"


@dataclass
class Session:
    state: str = field(default_factory=secrets.token_urlsafe)
    expires: float = field(default_factory=lambda: monotonic() + 600)
    lock: Lock = field(default_factory=Lock)
    client: Optional[SpotifyClient] = None
    preview: str = ""
    choices: list = field(default_factory=list)
    receipt: Optional[dict] = None
    submitted: Optional[tuple] = None
    playlist_id: Optional[str] = None


sessions = {}
registry = Lock()


def session(request):
    with registry:
        for sid in list(sessions):
            if sessions[sid].expires <= monotonic():
                sessions.pop(sid)
        return sessions.get(request.cookies.get(COOKIE))


@contextmanager
def connected(request):
    current = session(request)
    if not current or not current.client:
        raise HTTPException(401, "Connect to Spotify first.")
    if not current.lock.acquire(False):
        raise HTTPException(409, "Another request is still running.")
    try:
        yield current
    except HTTPException as exc:
        if exc.status_code == 401:
            current.client = None
        raise
    finally:
        current.lock.release()


@app.middleware("http")
async def private_responses(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
    return response


@app.get("/")
def home(request: Request):
    current = session(request)
    return templates.TemplateResponse(request=request, name="index.html", context={
        "connected": bool(current and current.client), "configured": configured(),
        "provider": PARAPHRASE_PROVIDER if PARAPHRASE_PROVIDER in ("ollama", "openai") else None,
    })


@app.get("/health")
def health():
    return {"status": "healthy", "spotify_configured": configured()}


@app.get("/auth-status")
def auth_status(request: Request):
    current = session(request)
    return {"authenticated": bool(current and current.client)}


def redirect(url, sid, age):
    response = RedirectResponse(url, status_code=303)
    response.set_cookie(COOKIE, sid, max_age=age, httponly=True, samesite="lax",
                        secure=os.getenv("SPOTIPY_REDIRECT_URI", "").startswith("https://"))
    return response


@app.get("/login")
def login(request: Request):
    if not configured():
        raise HTTPException(503, "Spotify isn't configured.")
    session(request)  # purge expired sessions
    sid, current = secrets.token_urlsafe(), Session()
    with registry:
        if len(sessions) >= 2048:
            raise HTTPException(503, "Too many sessions. Try again later.")
        sessions[sid] = current
    return redirect(auth_url(current.state), sid, 600)


@app.get("/callback")
def callback(request: Request, state: str = "", code: str = ""):
    current = session(request)
    with registry:
        if not current or not current.state or not secrets.compare_digest(
                current.state.encode(), state.encode()):
            raise HTTPException(400, "Login expired or invalid. Start again from the home page.")
        current.state = ""
        sessions.pop(request.cookies[COOKIE], None)
    if not code:
        return RedirectResponse("/?login=cancelled", status_code=303)
    try:
        current.client = SpotifyClient(code)
    except HTTPException:
        return RedirectResponse("/?login=failed", status_code=303)
    current.expires = monotonic() + 7200
    sid = secrets.token_urlsafe()
    with registry:
        sessions[sid] = current
    return redirect("/", sid, 7200)


@app.post("/logout")
def logout(request: Request):
    with registry:
        sessions.pop(request.cookies.get(COOKIE), None)
    return redirect("/", "", 0)


def valid(text):
    tokens = words(text)
    return len(text) <= 180 and 1 <= len(tokens) <= 24


@app.post("/generate-playlist")
def generate_playlist(request: Request, text: str = Form(...), variants: bool = Form(False)):
    if not valid(text):
        raise HTTPException(422, "Use 1–24 words, up to 180 characters.")
    with connected(request) as current:
        texts = [text.strip()]
        if variants:
            for variant in generate_paraphrases(text, n=2):
                if valid(variant) and variant not in texts:
                    texts.append(variant)
        result = candidates(current.client, texts)
        current.preview = secrets.token_urlsafe()
        current.choices = [[{song["id"] for song in group["songs"]}
                            for group in variant["playlist"]]
                           for variant in result["playlist_candidates"]]
        current.receipt = current.submitted = current.playlist_id = None
        return dict(result, preview=current.preview)


class Selection(BaseModel):
    preview: str
    title: str = Field(min_length=1, max_length=80)
    candidate: int = Field(ge=0)
    tracks: list[Optional[str]] = Field(max_length=24)


@app.post("/create-playlist")
def create_playlist(request: Request, selection: Selection):
    with connected(request) as current:
        if selection.preview != current.preview or selection.candidate >= len(current.choices):
            raise HTTPException(409, "Preview expired. Search again.")
        allowed = current.choices[selection.candidate]
        ids = [item for item in selection.tracks if item]
        if (not ids or not selection.title.strip() or len(allowed) != len(selection.tracks)
                or any(t is not None and t not in group for t, group in zip(selection.tracks, allowed))):
            raise HTTPException(422, "Choose tracks from this preview.")
        key = (selection.title.strip(), tuple(ids))
        if current.submitted and current.submitted != key:
            raise HTTPException(409, "Already submitted. Check Spotify before starting again.")
        if current.receipt:
            return current.receipt
        if not current.playlist_id:
            if current.submitted:
                raise HTTPException(409, "Already submitted. Check Spotify before starting again.")
            current.submitted = key
            try:
                current.playlist_id = current.client.create(key[0])
            except HTTPException as exc:
                if exc.status_code in (401, 403, 429):
                    current.submitted = None
                    raise
                raise HTTPException(502, "Creation not confirmed. Check Spotify before starting again.") from exc
        url = f"https://open.spotify.com/playlist/{current.playlist_id}"
        try:
            complete = current.client.add(current.playlist_id, ids)
        except HTTPException as exc:
            if exc.status_code == 429:
                return {"playlist_url": url, "complete": False,
                        "retry_after": int(exc.headers["Retry-After"])}
            if exc.status_code == 401:
                current.client = None
            complete = False
        current.receipt = {"playlist_url": url, "complete": complete}
        return current.receipt
