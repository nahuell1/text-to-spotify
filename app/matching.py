"""Match ordered phrases; each chosen title accounts only for its own indices."""
import re
import time
import unicodedata

from .spotify_client import ID


def words(text):
    normalized = unicodedata.normalize("NFC", text).replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized)


def key(text):
    return " ".join(words(text)).casefold().replace("'", "")


def options(phrase, tracks):
    target = key(phrase)
    found = {}
    for track in tracks:
        if not track or track.get("is_playable") is False or not ID.fullmatch(track.get("id") or ""):
            continue
        title = key(track.get("name") or "")
        if not target or f" {target} " not in f" {title} ":
            continue
        found.setdefault(track["id"], {
            "id": track["id"], "name": track["name"],
            "artist": ", ".join(a["name"] for a in track.get("artists", []) if a.get("name")),
            "score": 100 if title == target else 90,
        })
    return sorted(found.values(), key=lambda t: -t["score"])[:5]


def candidates(client, texts):
    cache = {}
    deadline = time.monotonic() + 22
    truncated = False
    output = []
    for text in texts:
        tokens = words(text)
        groups = []
        i = 0
        while i < len(tokens):
            for size in range(min(4, len(tokens) - i), 0, -1):
                phrase = " ".join(tokens[i:i + size])
                query = phrase.casefold()
                if query not in cache:
                    if len(cache) >= 40 or time.monotonic() > deadline:
                        truncated = True
                        break
                    cache[query] = options(query, client.search(query))
                if cache[query]:
                    groups.append({"phrase": phrase, "indices": list(range(i, i + size)),
                                   "songs": cache[query], "phrase_len": size})
                    i += size
                    break
            else:
                i += 1
            if truncated:
                break
        output.append({"paraphrase": text, "words": tokens, "playlist": groups,
                       "is_original": not output,
                       "coverage": sum(g["phrase_len"] for g in groups) / len(tokens)})
        if truncated:
            break
    return {"playlist_candidates": output, "truncated": truncated}
