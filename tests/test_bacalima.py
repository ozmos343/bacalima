import os
import unittest

import numpy as np

from bacalima.lexicon import MAX_PHONEMES, PAD, Lexicon
from bacalima.phonemes import (canonical, edit_distance, invented_spelling,
                               parse_phonemes, sub_cost)


def tiny_lexicon():
    entries = [
        ("lima", "en", ("l", "i", "m", "ə")),
        ("lima", "de", ("l", "i", "m", "a")),
        ("bach", "de", ("b", "a", "x")),
        ("back", "en", ("b", "æ", "k")),
        ("she", "en", ("ʃ", "i")),
        ("and", "en", ("æ", "n", "d")),
        ("hallo", "de", ("h", "a", "l", "o")),
        ("hello", "en", ("h", "ə", "l", "o")),
    ]
    tokens = sorted({t for _, _, phon in entries for t in phon})
    tid = {t: i for i, t in enumerate(tokens)}
    words, langs, codes, rows, lengths = [], [], [], [], []
    for word, lang, phon in entries:
        if lang not in langs:
            langs.append(lang)
        words.append(word)
        codes.append(langs.index(lang))
        row = np.full(MAX_PHONEMES, PAD, dtype=np.uint8)
        row[:len(phon)] = [tid[t] for t in phon]
        rows.append(row)
        lengths.append(len(phon))
    return Lexicon(words, langs, np.array(codes, dtype=np.uint8),
                   np.array(rows, dtype=np.uint8),
                   np.array(lengths, dtype=np.uint8), tokens)


class Phonemes(unittest.TestCase):
    def test_canonical_marks_and_conventions(self):
        self.assertEqual(canonical("iː"), "i")
        self.assertEqual(canonical("a1"), "a")
        self.assertEqual(canonical("ɹ"), "r")
        self.assertEqual(canonical("ʁ"), "r")
        self.assertEqual(canonical("oʊ"), "o")
        self.assertEqual(canonical("n̩"), "n")

    def test_confusability_costs(self):
        self.assertLess(sub_cost("p", "b"), sub_cost("p", "s"))
        self.assertLess(sub_cost("i", "ɪ"), sub_cost("i", "a"))
        self.assertGreater(sub_cost("p", "i"), 1.0)
        self.assertEqual(edit_distance(("b", "a"), ("b", "a")), 0.0)

    def test_invented_spelling_and_lengthening(self):
        self.assertEqual(invented_spelling(parse_phonemes("b a k ə l i m ə")),
                         "bakaleema")
        short = invented_spelling(("ʃ", "i"), [120, 140])
        long = invented_spelling(("ʃ", "i"), [120, 620])
        self.assertEqual(short, "shee")
        self.assertTrue(long.startswith("sheeee"), long)
        self.assertGreater(len(long), len(short))


class Decoder(unittest.TestCase):
    def test_nearest_bacalima_finds_lima_family(self):
        lex = tiny_lexicon()
        results = lex.nearest(parse_phonemes("b a k ə l i m ə"), k=4, max_len_diff=4)
        self.assertTrue(results)
        self.assertIn("lima", [r["word"] for r in results])

    def test_language_dial_restricts(self):
        lex = tiny_lexicon()
        results = lex.nearest(parse_phonemes("h a l o"), k=4,
                              lang_weights={"de": 0.0})
        self.assertTrue(all(r["lang"] == "de" for r in results))
        self.assertEqual(results[0]["word"], "hallo")

    def test_tile_she_and_bacalima(self):
        lex = tiny_lexicon()
        result = lex.tile(parse_phonemes("ʃ i æ n d b a k ə l i m ə"))
        spellings = [w["spelling"] for w in result["words"]]
        self.assertEqual(spellings[:2], ["she", "and"])
        self.assertIn("lima", spellings)

    def test_tile_invents_instead_of_forcing(self):
        lex = tiny_lexicon()
        result = lex.tile(parse_phonemes("ʒ ʒ ʒ ʒ"))
        self.assertTrue(any(w["word"] is None for w in result["words"]))


@unittest.skipUnless(os.path.exists(os.path.expanduser(
    "~/workspace/ipa-repo/repo.db")), "ipa-repo db not present")
class RealLexicon(unittest.TestCase):
    def test_bacalima_against_full_lexicon(self):
        lex = Lexicon.from_repo_db("~/workspace/ipa-repo/repo.db")
        self.assertGreater(len(lex), 850_000)
        counts = lex.counts()
        self.assertGreater(counts["en"], 130_000)  # after dedupe
        self.assertGreater(counts["de"], 700_000)
        results = lex.nearest(parse_phonemes("b a k ə l i m ə"), k=10)
        self.assertTrue(results)
        self.assertLess(results[0]["cost"], 2.0)


if __name__ == "__main__":
    unittest.main()
