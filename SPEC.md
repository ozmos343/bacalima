# bacalima — gibberish dictation / phoneme engine

status: spec + first slice, 2026-12-16. oz directive: spec it and start
working on it. name from the founding incident: 30s of dictated gibberish,
ios returned "bacalima. 5. ciao."

## problem

dictation forces sense. a language model deletes everything that does not
fit a plausible sentence, so nonsense speech, fake-language speech,
mumble-flow, lengthened vowels, and performance nuance are normalized away
before they are ever written down.

bacalima inverts the stack: match what was said to a sound. it does not
have to be sensible. it has to sound right — phonemes first, words second,
sense last and optional.

## consumers

- la.toys toy: speak gibberish, watch it land as sounds / invented
  spelling / nearest real words, language dial in hand.
- rhyming notebook: mumble-flow skeleton — hum/mumble a flow, get a
  syllable-and-stress skeleton with placeholder words at the right sounds,
  then write real lines into the holes.
- consumer two of the multilingual phonological repository (nov 20
  framing: code-switcher flipper zero; rhyme consumer one, this consumer
  two). the repository is the lexicon; bacalima is a decoder over it.
- later: essay/lyric capture where delivery is part of the text.

## core pipeline

```
audio ──► phoneme recognizer (no language model)
      ──► timed phoneme stream (token, start, end, confidence)
      ──► segmentation (pauses, breaths, stress groups)
      ──► lexicon decoder (nearest words by phonetic distance,
            tiling a stream into words, language dial)
      ──► renderers (sense dial + performance encoding)
```

### 1. phoneme recognizer

- acoustic model only. no word language model anywhere in the default
  path; any sense-making is a renderer the user dials up, never a filter
  on what was heard.
- slice model: `facebook/wav2vec2-xlsr-53-espeak-cv-ft` — wav2vec2
  XLSR-53 fine-tuned on multilingual Common Voice to emit espeak IPA
  phoneme labels (Xu, Baevski, Auli 2021), Apache-2.0, ~315M params,
  392-token vocab, 20ms/frame CTC, 16kHz mono in.
  https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft
- slice runtime: int8 ONNX export (356,531,084 bytes, sha256
  `1e772c31…fa0b`, vocab sha256 `d732ab24…7d0`) under onnxruntime CPU.
  fp32 is 1.26GB; int8 is the local/vm size. quantization moves
  posteriors, so thresholds calibrate on the exact file shipped.
- alternatives, evaluated not adopted:
  - `wav2vec2-lv-60-espeak-cv-ft`: same recipe, english-heavy pretrain;
    worse german/italian phone error than xlsr-53 in the ZIPA comparison
    table. fallback only.
  - distilled xlsr student ONNX (~77MB q4, browser wasm): la.toys
    candidate; provenance, license chain, and quality on gibberish all
    need verification before it ships anywhere.
  - Allosaurus uni2005: 11M params, universal phone recognizer, but
    GPL-3.0 code and unresolved weight licensing. comparison only,
    never bundled.
  - ZIPA: efficient multilingual phone recognition, permissive release
    claimed; released weights/license/size unverified. next probe.
  - whisper-class ASR: wrong tool. it is the sense-forcing machine this
    project exists to route around. allowed only as the top stop of the
    sense dial, clearly labeled.
- streaming: wav2vec2 CTC is offline/bidirectional. v1 is
  record-then-decode and chunked decode with overlap; true streaming
  waits on a smaller/streaming model choice (student, ZIPA) or
  chunk-boundary stitching proven on gibberish, not on read speech.
- confidence: keep per-frame posteriors, not just argmax. the decoder
  should eventually score words against the lattice/posteriors, so a
  phoneme the model was torn between (p/b, i/ɪ) costs less to match
  either way. argmax-only is the slice, lattice scoring is the design.

### 2. timed phoneme stream

canonical intermediate representation; every renderer and consumer reads
this, nothing reads raw model output directly.

```json
{
  "phonemes": [
    {"ipa": "ʃ", "start_ms": 1200, "end_ms": 1340, "conf": 0.91},
    {"ipa": "i", "start_ms": 1340, "end_ms": 1960, "conf": 0.88}
  ],
  "pauses": [{"start_ms": 1960, "end_ms": 2410}],
  "segments": [{"start_ms": 1200, "end_ms": 1960, "rms_db": -18.2}]
}
```

- normalization layer between model vocab and lexicon vocab: espeak
  tokens (tone digits, `a.ː`, aspiration, syllabic marks) and lexicon
  conventions (EN `oʊ`/`ɹ`, DE `oː`/`ʁ`/`x`, length marks) canonicalize
  to one token set for matching; original token and length/tone marks
  are preserved for rendering. length is data, not noise: `i` vs `iː`
  match at small cost, render differently.
- duration is data: a vowel held 600ms is not the same utterance as one
  held 90ms, and no renderer may silently collapse them.

### 3. segmentation

- pauses from CTC blank runs + energy silence; pause duration kept.
- breaths and laughter are segments with types, not deletions (v2:
  simple energy/spectral heuristics first, classifier only if heuristics
  fail on real recordings).
- stress groups / syllable nuclei estimated from vowel positions and
  duration/energy peaks; feeds the mumble-flow skeleton.
- segmentation proposes boundaries; the lexicon decoder may tile across
  a weak boundary or split inside a segment. boundaries are costs, not
  walls.

### 4. lexicon decoder

- lexicon: ipa-repo `repo.db`, 974,409 entries verified 2026-12-16
  (EN 135,166 CMUdict + DE 839,243 ipa-dict/Wiktionary). growth path is
  wiktionary IPA dumps per language (ipa-dict style), each new language
  an adapter + provenance row, never a silent merge. italian is the
  obvious third language (ciao is in the founding incident).
- nearest word: phonetic edit distance over canonical phoneme tokens,
  substitution cost from articulatory features (vowel height/backness/
  rounding; consonant place/manner/voicing), not flat levenshtein.
  p↔b and i↔ɪ are cheap; p↔i is not. indel cost below substitution of
  unlike sounds, so an extra mumbled consonant does not exile the match.
- tiling: dynamic programming over the phoneme stream, span → candidate
  words, total cost = phonetic distance + word penalty + language-switch
  penalty. output is n-best tilings, not one answer; the toy shows
  alternatives, the notebook picks one and keeps the rest a tap away.
- language dial: per-language weight added to every word of that
  language. stops: force EN, force DE, force IT, …, all languages at
  zero (accidental code-switch poem: a german compound wins a span
  because it genuinely sounds like what was said), and weighted blends.
  switch penalty is a separate knob from language weight.
- frequency prior: the db has none, and it shows — rare inflected forms
  and compounds compete equally with everyday words. v2 adds a prior
  (wordfreq-style lists per language, license-checked) as an additive
  cost term with its own dial; zero prior must remain available, because
  sometimes the weird word is the point.
- invented words are first-class: a span whose best real-word distance
  exceeds a threshold renders as invented spelling instead of being
  forced into the nearest real word. forcing is the failure mode of the
  incumbent; bacalima must be able to say "that was not a word, it was
  this sound."

### 5. sense dial

one stream, five stops, user-controlled, default low:

0. raw IPA with timing/length marks.
1. invented spelling: phoneme→grapheme rendering that sounds right read
   aloud (`bəkəlima`, `sheeeeee`), no claim of wordhood.
2. nearest real words per segment (n-best shown).
3. tiled words across the stream, language dial applied.
4. sensible sentence: optional LM rescoring of tilings. labeled as
   interpretation, never presented as transcription. this is the only
   stop where sense is allowed to win over sound, and only because the
   user turned the dial there.

### 6. performance encoding

the madness is part of the text:

- lengthened vowels render lengthened: duration → repeated letters in
  invented spelling (`and sheeeeee`), repeated `ː` or duration tag in
  IPA. repetition count from measured duration, capped, monotonic.
- pause length: short gap = space, longer = line break / explicit
  duration marker at high fidelity.
- volume: segment RMS → case/weight or explicit tag, renderer choice.
- pitch: median/range f0 per segment (autocorrelation first); contour
  rendering is an open design question, data capture is not.
- laughter, breaths, clicks, hums: typed segment markers inline
  (`[laugh]`, `[breath]`), never dropped.
- stress: capitalized or marked syllable in skeleton mode.

## api

library first, service second. python package `bacalima`:

```python
from bacalima import Lexicon, nearest, tile, transcribe

lex = Lexicon.from_repo_db("~/workspace/ipa-repo/repo.db")
nearest(lex, "b a k ə l i m ə", langs={"en": 0, "de": 0}, k=10)
tile(lex, phoneme_stream, word_penalty=0.35, switch_penalty=0.5)
transcribe("gibberish.wav")  # -> timed phoneme stream (dict above)
```

cli, same verbs:

```
bacalima match "b a k ə l i m ə" [--lang en|de|all] [-k 10]
bacalima tile "ʃ iː æ n d b a k ə l i m ə"
bacalima transcribe file.wav [--match] [--sense 0..4]
bacalima fetch-model
```

http service only when a consumer needs it (la.toys / notebook):
`POST /transcribe` (audio → stream + tilings), `POST /match`
(phonemes → nearest), `GET /health`. box-hosted next to the other
services, sqlite state per service if state appears at all; the lexicon
index is a derived cache, rebuildable from repo.db, never source of
truth.

## sequencing

1. slice (2026-12-16): lexicon nearest + tiling over repo.db EN+DE,
   int8 ONNX audio→phonemes→nearest end to end on synthetic gibberish,
   lengthened-vowel rendering, tests. cli only.
2. real-voice check: oz records actual gibberish/mumble-flow; measure
   where argmax phonemes diverge from what he meant to say; tune
   normalization + costs against that, not against read speech.
3. lattice/posterior scoring in the decoder; frequency prior; italian
   lexicon adapter.
4. la.toys toy (browser model or box service — decided by student-model
   verification) and rhyming-notebook skeleton import.
5. performance encoding v2: pitch contour, laughter/breath typing,
   stress skeleton export.
6. more languages from wiktionary IPA dumps, each with provenance and
   license recorded; language dial grows with the lexicon.

## open questions

- invented-spelling orthography: english-flavored graphemes always, or
  follow the language dial (german spelling of the same sounds reads
  very differently)? probably dial-following, unproven.
- how much frequency prior before nearest-words stops being funny/true
  and starts being dictation again? needs oz's ear on real output.
- tiling word penalty vs invented-word threshold: where does "not a
  word" win? tune on mumble-flow, where holes are expected.
- browser vs box for the toy: 77MB student in wasm vs service call.
  privacy, latency, and model quality pull in different directions.
- pitch contour rendering that a human can read at a glance.
- does the notebook want stress/syllable skeleton only, or placeholder
  words too? both available; default is oz's call after seeing output.
- model choice long-term: xlsr-53 int8 (356MB) vs ZIPA vs distilled
  student, judged on gibberish recordings, not benchmarks.
- wiktionary dump licensing per language (CC BY-SA share-alike reach
  into derived indexes) before any public deployment of the lexicon.

## non-goals

- accurate transcription of sensible speech. dictation already does
  that; bacalima is for everything dictation deletes.
- speaker identification, emotion inference, or any claim about the
  speaker beyond the sounds and their timing.
- silently correcting the user. every renderer above raw IPA is labeled
  with the dial stop that produced it.
