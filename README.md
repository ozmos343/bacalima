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

`#bacalima` in the lab on casuconsulto.click: drop a voice message,
get spelling + ipa + nearest + tiling back. rest-only poller
(`bacalima/discord_bot.py`, 20s poll, no gateway/intents) running as
a vm systemd service (`deploy/bacalima-discord.service`, install with
`deploy/install-discord.sh` — re-run after vm replacement; /etc is
ephemeral, the unit in this repo is canonical). engine stays on the
vm: the ec2 box has 909MB ram total and the model alone is 356MB.
language dial: caption `en`/`de` on an audio upload, or 🇺🇸/🇩🇪
reaction; default is all languages (code-switch poem mode).
posting in the channel is asking for the transcription; nothing
outside it is read. reply latency is tiling-bound (~90s for a
21-phoneme stream on the contended vm) until the trie-beam decoder.
