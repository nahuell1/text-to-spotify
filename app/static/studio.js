"use strict";
const el = id => document.getElementById(id);
const message = el("message");
let data, active, choices, recovery;
let timer;

function node(tag, text, className) {
  const item = document.createElement(tag);
  item.textContent = text;
  if (className) item.className = className;
  return item;
}

function update() {
  el("count").textContent = message.value.length + " / 180";
  el("preview").hidden = true;
  el("status").replaceChildren();
  data = null;
  recovery = null;
  clearInterval(timer);
  el("resume").hidden = true;
}
message.oninput = update;
document.querySelectorAll(".examples button").forEach(button => {
  button.onclick = () => {
    message.value = button.textContent;
    update();
    message.focus();
  };
});
if (el("variants")) el("variants").onchange = update;

// Only retain the unsent draft across the Spotify redirect, within this tab.
function remember() {
  try { sessionStorage.setItem("ttsDraft", message.value); } catch {}
}
try {
  message.value = sessionStorage.getItem("ttsDraft") || "";
  sessionStorage.removeItem("ttsDraft");
} catch {}
update();
if (el("connect")) el("connect").onclick = remember;
if (new URLSearchParams(location.search).has("login")) {
  el("status").textContent = "Spotify wasn’t connected. You can try again.";
}

async function request(path, options, area) {
  try {
    const response = await fetch(path, {method: "POST", ...options});
    const payload = await response.json();
    if (response.ok) return payload;
    area.textContent = typeof payload.detail === "string" ? payload.detail : "Please check your input.";
    if (response.status === 401) {
      const link = node("a", "Reconnect");
      link.href = "/login";
      link.onclick = remember;
      area.append(" ", link);
    }
  } catch {
    area.textContent = path === "/create-playlist"
      ? "No confirmation. Check your Spotify library before trying again."
      : "Couldn’t reach the server. Try again.";
  }
}

function busy(value) {
  document.querySelectorAll("input, textarea, select, button").forEach(control => {
    control.disabled = value;
  });
  el("rows").setAttribute("aria-busy", String(value));
}

function summarize() {
  const used = new Set();
  const covered = new Set();
  let count = 0;
  el("rows").querySelectorAll(".track").forEach((row, i) => {
    const group = active.playlist[i];
    const chosen = group.songs.find(song => song.id === choices[i]);
    const note = row.querySelector("small");
    note.replaceChildren();
    if (!chosen) {
      note.textContent = "Skipped";
      return;
    }
    group.indices.forEach(index => covered.add(index));
    count++;
    const link = node("a", "Open in Spotify");
    link.href = "https://open.spotify.com/track/" + chosen.id;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    note.append(chosen.name + " · " + chosen.artist + " · ", link);
    if (used.has(chosen.id)) note.append(" · Repeated track");
    used.add(chosen.id);
  });
  el("coverage").replaceChildren();
  active.words.forEach((word, i) => {
    el("coverage").append(covered.has(i) ? node("mark", word) : node("span", word, "missed"), " ");
  });
  el("summary").textContent = active.playlist.length
    ? count + " tracks · " + covered.size + "/" + active.words.length + " words covered · Dotted words are missing."
    : "No matching titles. Try a shorter phrase or different wording.";
  el("save").hidden = !count;
}

function render() {
  const index = Number(el("candidate").value);
  active = data.playlist_candidates[index];
  choices = active.picks;
  el("rows").replaceChildren();
  active.playlist.forEach((group, i) => {
    const row = node("div", "", "track");
    const label = node("label", String(i + 1).padStart(2, "0") + " / " + group.phrase);
    const select = node("select", "");
    group.songs.forEach(song => select.add(new Option(
      song.name + " — " + song.artist + (song.score === 100 ? " · Exact" : " · Includes phrase"),
      song.id)));
    select.add(new Option("Skip this phrase", ""));
    select.value = choices[i] || "";
    select.onchange = () => {
      choices[i] = select.value || null;
      summarize();
    };
    label.append(select);
    row.append(label, node("small", ""));
    el("rows").append(row);
  });
  summarize();
}

el("candidate").onchange = render;
el("search").onsubmit = async event => {
  event.preventDefault();
  if (!el("find")) return;
  update();
  const body = new FormData();
  body.set("text", message.value.trim());
  body.set("variants", String(Boolean(el("variants")?.checked)));
  busy(true);
  el("status").textContent = "Looking for titles on Spotify…";
  data = await request("/generate-playlist", {body}, el("status"));
  busy(false);
  if (!data) return;
  el("status").replaceChildren();
  el("result").replaceChildren();
  el("limited").hidden = !data.truncated;
  el("candidate").replaceChildren();
  el("version").hidden = data.playlist_candidates.length === 1;
  data.playlist_candidates.forEach((variant, i) => {
    const used = new Set();
    variant.picks = variant.playlist.map(group => {
      const song = group.songs.find(item => !used.has(item.id)) || group.songs[0];
      used.add(song.id);
      return song.id;
    });
    el("candidate").add(new Option((i ? "Alternative" : "Original") + " · " + variant.paraphrase, i));
  });
  el("preview").hidden = false;
  render();
  el("heading").focus();
};

function offerResume(seconds) {
  const button = el("resume");
  const until = Date.now() + seconds * 1000;
  button.hidden = false;
  function tick() {
    const left = Math.max(0, Math.ceil((until - Date.now()) / 1000));
    button.disabled = Boolean(left);
    button.textContent = left ? "Retry in " + left + " seconds" : "Add tracks to existing playlist";
    if (!left) clearInterval(timer);
  }
  clearInterval(timer);
  timer = setInterval(tick, 1000);
  tick();
}

async function submit(body) {
  busy(true);
  const area = el("result");
  area.textContent = recovery ? "Adding songs to the existing playlist…" : "Creating your private playlist…";
  const saved = await request("/create-playlist", {headers: {"Content-Type": "application/json"}, body}, area);
  busy(false);
  if (saved || recovery) {
    el("save").hidden = true;
    el("preview").querySelectorAll("select").forEach(select => { select.disabled = true; });
  }
  if (!saved) return;
  const retry = saved.retry_after;
  recovery = Number.isInteger(retry) ? body : null;
  el("resume").hidden = !recovery;
  area.textContent = saved.complete ? "Private playlist created. "
    : recovery ? "Playlist created. Spotify asked us to wait before adding songs. "
    : "Playlist created, but tracks weren’t confirmed. Check it before starting another. ";
  const link = node("a", "Open playlist in Spotify");
  link.href = saved.playlist_url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  area.append(link);
  if (recovery) offerResume(retry);
  link.focus();
}

el("resume").onclick = () => {
  if (recovery && !el("resume").disabled) submit(recovery);
};

el("save").onsubmit = event => {
  event.preventDefault();
  if (!data || el("create").disabled) return;
  const body = JSON.stringify({tracks: choices, title: el("title").value,
    preview: data.preview, candidate: Number(el("candidate").value)});
  submit(body);
};
