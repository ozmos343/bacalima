"""bacalima discord poller: voice message in #bacalima -> sounds out.

rest-only, no gateway/intents (same pattern as the other casu pollers).
polls one channel, finds new voice-message (or plain audio) attachments,
runs the phoneme engine, replies with spelling / ipa / nearest / tiling.

posting a voice message in the channel is asking for the transcription;
nothing outside the channel is ever read.

env:
  DISCORD_BOT_TOKEN     bot token (systemd EnvironmentFile, never in repo)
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


def audio_attachment(message):
    """the voice/audio attachment on a message, or None."""
    for att in message.get("attachments") or []:
        if att.get("flags", 0) & VOICE_FLAG:
            return att
        if (att.get("content_type") or "").startswith("audio/"):
            return att
    return None


def lang_weights_for(message):
    """language dial: caption word or flag reaction; default all languages."""
    content = (message.get("content") or "").lower()
    reactions = {r.get("emoji", {}).get("name")
                 for r in message.get("reactions") or []}
    if "🇩🇪" in reactions or content.strip() in ("de", "german", "deutsch"):
        return {"de": 0.0}, "de"
    if "🇺🇸" in reactions or content.strip() in ("en", "english"):
        return {"en": 0.0}, "en"
    return None, "all"


def format_reply(result, lang_label):
    """transcribe+match result dict -> discord reply text (lowercase)."""
    lines = [f"**{result['spelling'] or '(silence)'}**"]
    if result.get("ipa"):
        lines.append(f"ipa: /{result['ipa']}/")
    for seg in result.get("segments", []):
        tiling = seg.get("tiling") or {}
        words = tiling.get("words") or []
        if words:
            rendered = " ".join(
                w["spelling"] + (f"[{w['lang']}]" if w.get("lang") else "")
                for w in words)
            lines.append(f"tiling: {rendered}")
        nearest = seg.get("nearest") or []
        if nearest:
            lines.append("nearest: " + " · ".join(
                f"{r['word']}[{r['lang']}] {r['cost']:.2f}" for r in nearest))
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
                 transcribe_fn=None):
        self.discord = discord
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
            self.discord.reply(self.channel_id, message["id"], text)
        return text

    def poll_once(self, dry_run=False):
        messages = self.discord.messages(self.channel_id)
        fresh = []
        for message in reversed(messages or []):  # oldest first
            if message["id"] in self.state["seen"]:
                continue
            att = audio_attachment(message)
            if att:
                fresh.append((message, att))
        for message, att in fresh:
            # mark seen before processing: a crash loses one message
            # rather than replying twice. logged either way.
            self.state["seen"].append(message["id"])
            self.save_state()
            log("voice message", message["id"], "from",
                (message.get("author") or {}).get("username"))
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
                        self.discord.reply(
                            self.channel_id, message["id"],
                            "couldn't hear that one. the ears are new, "
                            "try again?")
                    except Exception:
                        pass
            self.save_state()
        self.state["last_error"] = None
        self.save_state()  # heartbeat: last_poll proves the loop is alive
        return len(fresh)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bacalima-discord")
    parser.add_argument("--once", action="store_true",
                        help="poll once and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="print replies instead of posting")
    args = parser.parse_args(argv)

    token = os.environ.get("DISCORD_BOT_TOKEN")
    if not token:
        print("DISCORD_BOT_TOKEN not set", file=sys.stderr)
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
    poller = Poller(Discord(token), channel_id, state_path, lexicon)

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
