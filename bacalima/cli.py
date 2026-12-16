"""bacalima cli: match / tile / transcribe / fetch-model."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .lexicon import Lexicon
from .phonemes import invented_spelling, parse_phonemes

DEFAULT_DB = os.path.expanduser("~/workspace/ipa-repo/repo.db")


def _lang_weights(spec):
    if spec in (None, "all"):
        return None
    weights = {}
    for part in spec.split(","):
        if ":" in part:
            lang, w = part.split(":", 1)
            weights[lang.strip()] = float(w)
        else:
            weights[part.strip()] = 0.0
    return weights


def _lexicon(args):
    return Lexicon.from_repo_db(args.db)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bacalima")
    parser.add_argument("--db", default=DEFAULT_DB,
                        help="ipa-repo repo.db path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("match", help="nearest words for a phoneme string")
    p.add_argument("phonemes", help='e.g. "b a k ə l i m ə"')
    p.add_argument("--lang", default="all",
                   help="all | en | de | en:0,de:0.5 ...")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--len-diff", type=int, default=None)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("tile", help="tile a phoneme stream into words")
    p.add_argument("phonemes")
    p.add_argument("--lang", default="all")
    p.add_argument("--word-penalty", type=float, default=0.35)
    p.add_argument("--switch-penalty", type=float, default=0.5)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("transcribe", help="audio file -> phonemes (+words)")
    p.add_argument("audio")
    p.add_argument("--lang", default="all")
    p.add_argument("--match", action="store_true",
                   help="also nearest/tile each segment")
    p.add_argument("--json", action="store_true")

    sub.add_parser("fetch-model", help="download + verify the phoneme model")

    args = parser.parse_args(argv)

    if args.cmd == "fetch-model":
        from .audio import fetch_model
        print(fetch_model())
        return 0

    if args.cmd == "match":
        lex = _lexicon(args)
        query = parse_phonemes(args.phonemes)
        results = lex.nearest(query, k=args.k, max_len_diff=args.len_diff,
                              lang_weights=_lang_weights(args.lang))
        if args.json:
            print(json.dumps({"query": " ".join(query),
                              "spelling": invented_spelling(query),
                              "results": results}, ensure_ascii=False, indent=2))
        else:
            print(f"query: {' '.join(query)}  spelling: {invented_spelling(query)}")
            for r in results:
                print(f"  {r['cost']:6.3f}  [{r['lang']}] {r['word']}  /{r['ipa']}/")
        return 0

    if args.cmd == "tile":
        lex = _lexicon(args)
        stream = parse_phonemes(args.phonemes)
        result = lex.tile(stream, word_penalty=args.word_penalty,
                          switch_penalty=args.switch_penalty,
                          lang_weights=_lang_weights(args.lang))
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(" ".join(w["spelling"] for w in result["words"]))
            for w in result["words"]:
                tag = w["lang"] or "invented"
                print(f"  [{tag}] {w['spelling']}  /{w['ipa']}/  cost {w['cost']}")
            print(f"total cost {result['total_cost']}")
        return 0

    if args.cmd == "transcribe":
        from .audio import transcribe
        result = transcribe(args.audio)
        if args.match:
            lex = _lexicon(args)
            weights = _lang_weights(args.lang)
            for seg in result["segments"]:
                seg["nearest"] = (lex.nearest(tuple(seg["phonemes"]), k=5,
                                              lang_weights=weights)
                                  if len(seg["phonemes"]) <= 12 else [])
                seg["tiling"] = lex.tile(tuple(seg["phonemes"]),
                                         lang_weights=weights)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"ipa:      {result['ipa']}")
            print(f"spelling: {result['spelling']}")
            for seg in result["segments"]:
                print(f"  {seg['start_ms']:6d}-{seg['end_ms']:6d}ms "
                      f"{seg['spelling']}  /{seg['ipa']}/  "
                      f"rms {seg['rms_db']}db f0 {seg['median_f0_hz']}")
                for r in seg.get("nearest", []):
                    print(f"      {r['cost']:6.3f} [{r['lang']}] {r['word']} /{r['ipa']}/")
                if "tiling" in seg:
                    print("      tiling: " + " ".join(
                        w["spelling"] for w in seg["tiling"]["words"]))
            for pause in result["pauses"]:
                print(f"  pause {pause['start_ms']}-{pause['end_ms']}ms "
                      f"({pause['end_ms'] - pause['start_ms']}ms)")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
