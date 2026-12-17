"""bacalima discord poller: voice message in #bacalima -> sounds out.

rest-only, no gateway/intents (same pattern as the other casu pollers).
polls one channel, finds new voice-message (or plain audio) attachments,
runs the phoneme engine, replies with spelling / ipa / nearest / tiling.

posting a voice message in the channel is asking for the transcription;
nothing outside the channel is ever read.

env:
  DISCORD_BOT_TOKEN     tacitus token, read-only here: poll the channel
  BACALIMA_RELAY_URL    mu relay base (default https://api.casuconsulto.click);
                        replies post as mu via gigglebitch-api, channel-locked
  BACALIMA_SERVICE_TOKEN  relay bearer (systemd EnvironmentFile, never in repo)
  BACALIMA_CHANNEL_ID   channel to watch (default: #bacalima in the lab)
  BACALIMA_STATE        state json path (seen ids, counters)
  BACALIMA_DB           ipa-repo repo.db path
  BACALIMA_POLL_SECS    poll interval (default 20)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

API = "https://discord.com/api/v10"
DEFAULT_CHANNEL = "1582911912558067887"  # #bacalima, the lab, casuconsulto.click
VOICE_FLAG = 1 << 13  # IS_VOICE_MESSAGE attachment flag
MAX_BYTES = 25 * 1024 * 1024
MAX_TILE_PHONEMES = 64


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


class Discord:
    def __init__(self, token):
        self.token = token

    def _req(self, method, path, body=None):
        # the vm egress proxy occasionally truncates responses
        # (IncompleteRead); gzip + retry rides over it. POSTs retry too:
        # a truncated response may mean the reply landed anyway, and a
        # duplicate reply beats a lost one for a toy channel. (v1 call)
        data = json.dumps(body).encode() if body is not None else None
        last = None
        for attempt in range(4):
            req = urllib.request.Request(
                API + path, data=data, method=method,
                headers={"Authorization": f"Bot {self.token}",
                         "Content-Type": "application/json",
                         "Accept-Encoding": "gzip",
                         "User-Agent": "bacalima (casuconsulto.click)"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                    return json.loads(raw) if raw else None
            except Exception as e:
                last = e
                time.sleep(1 + attempt * 2)
        raise last

    def messages(self, channel_id, limit=20):
        return self._req("GET", f"/channels/{channel_id}/messages?limit={limit}")

    def reply(self, channel_id, message_id, content):
        return self._req("POST", f"/channels/{channel_id}/messages", {
            "content": content,
            "message_reference": {"message_id": message_id,
                                  "fail_if_not_exists": False},
            "allowed_mentions": {"parse": []}})


class Relay:
    """post replies as mu through gigglebitch-api; mu's token stays on
    the box, this side only holds a channel-locked service token."""

    def __init__(self, base_url, service_token):
        self.base_url = base_url.rstrip("/")
        self.service_token = service_token

    def _call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base_url + path, data=data, method=method,
            headers={"Authorization": f"Bearer {self.service_token}",
                     "Content-Type": "application/json",
                     "User-Agent": "bacalima (casuconsulto.click)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    def next_job(self):
        return self._call("GET", "/bacalima/jobs/next").get("job")

    def ack_job(self, message_id):
        return self._call("POST", "/bacalima/jobs/ack",
                          {"message_id": message_id})

    def reply(self, channel_id, message_id, content):
        data = json.dumps({"content": content,
                           "message_id": message_id}).encode()
        last = None
        for attempt in range(4):
            req = urllib.request.Request(
                self.base_url + "/bacalima/reply", data=data, method="POST",
                headers={"Authorization": f"Bearer {self.service_token}",
                         "Content-Type": "application/json",
                         "User-Agent": "bacalima (casuconsulto.click)"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read())
            except Exception as e:
                last = e
                time.sleep(1 + attempt * 2)
        raise last


def audio_attachment(message):
    """the voice/audio attachment on a message, or None."""
    for att in message.get("attachments") or []:
        if att.get("flags", 0) & VOICE_FLAG:
            return att
        if (att.get("content_type") or "").startswith("audio/"):
            return att
    return None


def lang_weights_for(message):
    """language dial: caption word or flag reaction; default english
    (oz, 2026-12-17: german out of the tiling for now; caption "all"
    or "de" still asks for it explicitly)."""
    content = (message.get("content") or "").lower()
    reactions = {r.get("emoji", {}).get("name")
                 for r in message.get("reactions") or []}
    if "🇩🇪" in reactions or content.strip() in ("de", "german", "deutsch"):
        return {"de": 0.0}, "de"
    if content.strip() in ("all", "alle"):
        return None, "all"
    return {"en": 0.0}, "en"


def format_reply(result, lang_label):
    """transcribe+match result dict -> discord reply text (lowercase)."""
    lines = [f"**{result['spelling'] or '(silence)'}**"]
    if result.get("ipa"):
        lines.append(f"ipa: /{result['ipa']}/")
    for seg in result.get("segments", []):
        tiling = seg.get("tiling") or {}
        words = tiling.get("words") or []
        if words:
            # no [lang] notation (oz, 2026-12-17): when more languages
            # join, words just come out as themselves.
            rendered = " ".join(w["spelling"] for w in words)
            lines.append(f"tiling: {rendered}")
        nearest = seg.get("nearest") or []
        if nearest:
            lines.append("nearest: " + " · ".join(
                f"{r['word']} {r['cost']:.2f}" for r in nearest))
    dur = result.get("duration_ms", 0) / 1000
    lines.append(f"-# bacalima · {dur:.1f}s · lang {lang_label} · "
                 "sounds, not sense")
    text = "\n".join(lines)
    if len(text) > 1900:  # discord cap is 2000; drop nearest lines first
        lines = [l for l in lines if not l.startswith("nearest:")]
        text = "\n".join(lines)
    return text[:1900]


class Poller:
    def __init__(self, discord, channel_id, state_path, lexicon,
                 transcribe_fn=None, poster=None):
        self.discord = discord
        self.poster = poster or discord  # replies go through poster (mu relay)
        self.channel_id = channel_id
        self.state_path = Path(state_path)
        self.lexicon = lexicon
        if transcribe_fn is None:
            from .audio import transcribe as transcribe_fn
        self.transcribe_fn = transcribe_fn
        self.state = {"seen": [], "processed": 0, "last_error": None}
        if self.state_path.exists():
            try:
                self.state.update(json.loads(self.state_path.read_text()))
            except Exception as e:  # corrupt state: start fresh, say so
                log("state unreadable, starting fresh:", e)

    def save_state(self):
        self.state["seen"] = self.state["seen"][-500:]
        self.state["last_poll"] = int(time.time())
        tmp = self.state_path.with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_path)

    def process(self, message, att, dry_run=False):
        weights, lang_label = lang_weights_for(message)
        url = att["url"]
        suffix = Path(att.get("filename") or "voice.ogg").suffix or ".ogg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            tmp = Path(f.name)
            req = urllib.request.Request(
                url, headers={"User-Agent": "bacalima (casuconsulto.click)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise RuntimeError("audio too large")
            f.write(data)
        try:
            result = self.transcribe_fn(str(tmp))
        finally:
            tmp.unlink(missing_ok=True)
        for seg in result.get("segments", []):
            phonemes = tuple(seg["phonemes"])
            seg["nearest"] = (self.lexicon.nearest(
                phonemes, k=5, lang_weights=weights)
                if len(phonemes) <= 12 else [])
            seg["tiling"] = (self.lexicon.tile(phonemes, lang_weights=weights)
                             if len(phonemes) <= MAX_TILE_PHONEMES
                             else {"words": [], "total_cost": None})
        text = format_reply(result, lang_label)
        if dry_run:
            log("dry-run reply:\n" + text)
        else:
            self.poster.reply(self.channel_id, message["id"], text)
        return text

    def poll_once(self, dry_run=False):
        """claim one queued job (mu enqueued it), process, ack.

        mu is the ears: it has the message-content intent and a
        gateway. tacitus rest reads of other people's voice messages
        return attachments stripped, which is how v1 silently never
        heard anything but itself.
        """
        job = self.poster.next_job()
        if not job:
            self.state["last_error"] = None
            self.save_state()  # heartbeat
            return 0
        message = {"id": job["message_id"],
                   "content": job.get("content", ""),
                   "author": {"username": job.get("author_name", "?")}}
        att = {"url": job["attachment_url"],
               "filename": job.get("filename", "voice-message.ogg")}
        if message["id"] in self.state["seen"]:
            self.poster.ack_job(message["id"])  # duplicate claim, drop
            return 0
        self.state["seen"].append(message["id"])
        self.save_state()
        log("voice message", message["id"], "from",
            message["author"]["username"])
        try:
            self.process(message, att, dry_run=dry_run)
            self.state["processed"] += 1
            self.state["last_error"] = None
            log("replied to", message["id"])
        except Exception as e:
            self.state["last_error"] = f"{type(e).__name__}: {e}"
            log("failed on", message["id"], self.state["last_error"])
            if not dry_run:
                try:
                    self.poster.reply(
                        self.channel_id, message["id"],
                        "couldn't hear that one. the ears are new, "
                        "try again?")
                except Exception:
                    pass
        self.poster.ack_job(message["id"])
        self.save_state()
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bacalima-discord")
    parser.add_argument("--once", action="store_true",
                        help="poll once and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="print replies instead of posting")
    args = parser.parse_args(argv)

    token = os.environ.get("DISCORD_BOT_TOKEN", "")  # legacy read path
    if not os.environ.get("BACALIMA_SERVICE_TOKEN"):
        print("BACALIMA_SERVICE_TOKEN not set", file=sys.stderr)
        return 2
    channel_id = os.environ.get("BACALIMA_CHANNEL_ID", DEFAULT_CHANNEL)
    state_path = os.environ.get(
        "BACALIMA_STATE",
        os.path.expanduser("~/workspace/bacalima/state/discord-state.json"))
    db = os.environ.get(
        "BACALIMA_DB", os.path.expanduser("~/workspace/ipa-repo/repo.db"))
    poll_secs = int(os.environ.get("BACALIMA_POLL_SECS", "20"))

    from .lexicon import Lexicon
    log("loading lexicon…")
    lexicon = Lexicon.from_repo_db(db)
    log(f"lexicon ready: {len(lexicon)} words; watching {channel_id}")
    relay_url = os.environ.get("BACALIMA_RELAY_URL",
                               "https://api.casuconsulto.click")
    service_token = os.environ.get("BACALIMA_SERVICE_TOKEN")
    poster = Relay(relay_url, service_token)
    log(f"mu hears + posts via relay {relay_url}; engine here")
    poller = Poller(Discord(token), channel_id, state_path, lexicon,
                    poster=poster)

    if args.once:
        n = poller.poll_once(dry_run=args.dry_run)
        log(f"once: {n} new voice message(s)")
        return 0
    while True:
        try:
            poller.poll_once(dry_run=args.dry_run)
        except Exception as e:  # network blip etc: log, keep polling
            log("poll error:", type(e).__name__, e)
            poller.state["last_error"] = f"poll {type(e).__name__}: {e}"
            poller.save_state()
        time.sleep(poll_secs)


if __name__ == "__main__":
    sys.exit(main())
