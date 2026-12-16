# bacalima feasibility probe — 2026-12-16

measured on the vm (4 cpu, 8GB, contended; wall >> user time in
several runs, warm in-process numbers noted where taken).

## phoneme ASR model options

| model | size | license | output | verdict |
|---|---|---|---|---|
| facebook/wav2vec2-xlsr-53-espeak-cv-ft | 315M params, fp32 1.26GB, int8 ONNX 356,531,084 B | Apache-2.0 | espeak IPA, 392 tokens, 20ms CTC frames, no LM | **slice model** |
| facebook/wav2vec2-lv-60-espeak-cv-ft | same class, int8 ONNX ~355MB | Apache-2.0 | same | fallback; english-heavy pretrain, worse DE/IT phone error in ZIPA table |
| distilled xlsr student ONNX | ~77MB q4 | Apache-2.0 claimed | same vocab | la.toys/browser candidate; provenance + gibberish quality unverified |
| Allosaurus uni2005 | 11M params | GPL-3.0 code, weight license unresolved | universal phones | comparison only, never bundle |
| ZIPA | efficient family, sizes unverified | permissive claimed | multilingual phones | next probe |
| whisper-class ASR | various | various | words, LM-forced sense | wrong tool; sense-dial top stop only |

slice artifact pinned: int8 ONNX sha256
`1e772c31e0c62e74a8b9e6feeb7a2d35a27464d6f210512b7e53a3b63707fa0b`,
vocab sha256
`d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0`
(matches the export repo's published hashes; vocab is the upstream
facebook vocab). streaming: none of the wav2vec2 options stream;
record-then-decode / chunked for now.

## lexicon matching prototype

lexicon verified by direct db read: repo.db entries 974,409
(EN 135,166 + DE 839,243); 876,931 after dedupe + phrase-entry + >32-phoneme filtering
(EN 134,890 + DE 742,041; 83,736 skipped).
nearest = articulatory edit distance, numpy DP over length-windowed
candidate pool. warm load ~1.7s; first index build 2m57s wall /
43s user. nearest warm: short query 0.03–0.3s, 8-phoneme query
1.0s at length-diff 1, 3.2s at diff 2, 6.3s at diff 4 (pool
776,789) — default diff 2, wider rarely changes the winner.
tiling a 16-phoneme stream: ~66s wall contended; candidate
generation per span is the bottleneck. trie-beam decoder or a warm
service is the fix, in that order of preference.

`match "b a k ə l i m ə"` (all languages):
michaelina [en] 1.071, Watteline [de] 1.175, Gackerliese [de] 1.210,
macarena [en] 1.226, Ballerine [de] 1.315, Tagelöhner [de] 1.416.
EN-only: michaelina, macarena, michelina, boutilier, catalina.
DE-only: Watteline, Gackerliese, Ballerine, Tagelöhner, Vaterliebe.
finding: m↔n is cheap, so -lina beats -lima; no frequency prior in
the db means obscure exact forms (buckel, eamer, sze, shih) beat
everyday words (she, back, lima) in tiling. frequency prior with a
zero setting is v2, per spec.

tiling demos:
- all: `b a k ə l i m ə` → Backe Riemer [de/de]
- EN: → byker lema
- `ʃ i æ n d ʃ i æ n d b a k ə l i m ə tʃ aʊ` →
  sze and sze and byker lema ciao

## audio slice (synthetic gibberish, ffmpeg flite slt voice)

`bacalima she and she and bacalima ciao` →
ipa `b a k ɑ h l i m ʌ ʃ i æ n d ʃ i æ n d a k ʌ l i m ʌ tʃ i a l`,
spelling `bakahleemuhsheeandsheeandakuhleemuhcheeal`,
tiling `bike osley mushy and sze ander kully murchie`.
she/and exact; bacalima recognizably itself both times (extra h,
vowel shifts, dropped initial b once); ciao → tʃ i a l.

lengthening: CTC argmax runs are spiky — a held vowel is mostly
blank frames, so duration is measured from trailing energy to the
next onset, and a pause must be blank *and* quiet. time-stretched
`she and bacalima` → `sheeeeeenbakaaaaaaalm`. real inserted silence
(0.8s) detected as a 1240ms pause and segments split correctly.
flite pronounces written `sheeeeee` as she-ree-ree, so synthetic
lengthening tests need stretching, not spelling.

## blockers / next

- no oz-voice gibberish yet: all tuning so far is synthetic. next
  step is a real recording; costs/normalization tune against that.
- tiling speed (above) before any interactive consumer.
- frequency prior before nearest-words feels like dictation again.
- italian lexicon adapter (ciao deserves a home lexicon).
- student/ZIPA verification before la.toys decides browser vs box.
