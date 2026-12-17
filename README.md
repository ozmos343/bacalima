# bacalima

gibberish dictation: match what you say to a sound. it does not have to
be sensible, it has to sound right.

dictation forces sense and deletes everything that does not fit a
sentence. bacalima inverts it: a phoneme recognizer with no language
model hears the sounds, then a lexicon decoder finds the nearest real
words by phonetic distance — in english, german, or all languages at
once, accidental code-switch poem included. lengthened vowels render
lengthened (`and sheeeeee`). invented spelling is a first-class output;
gibberish is never forced into a word that does not sound like it.

full design: [SPEC.md](SPEC.md). measured slice results:
[FEASIBILITY.md](FEASIBILITY.md).

## slice (2026-12-16)

```
python3 -m bacalima match "b a k ə l i m ə"
python3 -m bacalima match "b a k ə l i m ə" --lang en
python3 -m bacalima tile "ʃ i æ n d b a k ə l i m ə"
python3 -m bacalima fetch-model
python3 -m bacalima transcribe gibberish.wav --match
```

- lexicon: ipa-repo `repo.db` (EN 135,166 + DE 839,243 entries;
  876,931 after dedupe/phrase/overlong filtering (EN 134,890 + DE 742,041)), articulatory-feature
  edit distance, numpy-vectorized over the whole lexicon, per-language
  candidate quotas, tiling DP with word + language-switch penalties and
  an invented-spelling escape hatch.
- audio: `facebook/wav2vec2-xlsr-53-espeak-cv-ft` int8 ONNX
  (Apache-2.0, 356MB, sha256-pinned), onnxruntime CPU, 20ms CTC frames,
  timed phoneme stream with confidence, pause detection
  (blank + quiet), duration from trailing energy so held vowels
  measure as held, segment RMS + median f0.
- needs: python3 + numpy; audio path also onnxruntime + ffmpeg.
  lexicon index caches to `~/.cache/bacalima/` (first build ~3min
  wall on the vm, ~2s warm load).

## status

spec + working slice. not yet: real-voice tuning (oz gibberish),
frequency prior, lattice scoring, italian lexicon, la.toys toy,
rhyming-notebook skeleton import. see SPEC.md sequencing.

## discord (2026-12-16)

`#bacalima` in the lab on casuconsulto.click, and **mu** does it:
mu hears voice messages (message-content intent + gateway — the
tacitus admin bot has neither, and rest reads of other people's
voice messages return attachments stripped, which is how v1
silently heard nothing but itself), enqueues the attachment url in
gigglebitch-api on the box, the vm poller claims the job, runs the
engine, and replies as mu through the api's channel-locked relay
(`POST /bacalima/reply`, service-token auth, rate-capped). mu's
token never leaves the box; the vm holds only a service token that
can post in one channel. engine stays on the vm: the box has 909MB
ram total and the model alone is 356MB.

poller: `bacalima/discord_bot.py`, vm systemd service
(`deploy/bacalima-discord.service`, install with
`deploy/install-discord.sh` — re-run after vm replacement; /etc is
ephemeral, the unit in this repo is canonical). relay + queue:
`bacalima_relay.py` in gigglebitch-api; enqueue hook in
gigglebitch-bot `bot.py` (helpers above the `@bot.event` decorator,
never between it and `on_message`).

language dial: caption `en`/`de` on an audio upload; default is all
languages (code-switch poem mode). posting in the channel is asking
for the transcription; nothing outside it is read, and clown
learning does not capture there. reply latency is tiling-bound
(~2min for a 21-phoneme stream on the contended vm) until the
trie-beam decoder. long-term shape: mu-native handler calling a
bacalima api directly, once the distilled student model proves out
on gibberish and the engine can live on the box.
