"""lexicon decoder over ipa-repo repo.db.

entries are stored as a padded uint8 phoneme-id matrix so nearest-word
search is a numpy-vectorized edit-distance DP over the whole lexicon
(974k entries) instead of a python loop per word. substitution costs
come from articulatory features (phonemes.sub_cost).
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sqlite3
from pathlib import Path

import numpy as np

from .phonemes import INDEL, canonical_seq, invented_spelling, sub_cost

PAD = 255
MAX_PHONEMES = 32


class Lexicon:
    def __init__(self, words, lang_names, lang_codes, matrix, lengths,
                 id_to_token, skipped=0):
        self.words = words
        self.lang_names = lang_names
        self.lang_codes = lang_codes          # uint8 per entry
        self.matrix = matrix                  # uint8 [n, MAX_PHONEMES]
        self.lengths = lengths                # uint8 per entry
        self.id_to_token = id_to_token
        self.token_to_id = {t: i for i, t in enumerate(id_to_token)}
        self.skipped = skipped
        if len(lengths) and not bool(np.all(np.diff(lengths.astype(int)) >= 0)):
            order = np.argsort(lengths, kind="stable")
            self.words = [words[i] for i in order]
            self.lang_codes = lang_codes[order]
            self.matrix = matrix[order]
            self.lengths = lengths[order]
        self._nearest_cache = {}
        cost = np.full((256, 256), 10.0, dtype=np.float32)
        for i, a in enumerate(id_to_token):
            for j, b in enumerate(id_to_token):
                cost[i, j] = sub_cost(a, b)
        self._cost = cost

    def __len__(self):
        return len(self.words)

    def counts(self):
        return {name: int((self.lang_codes == i).sum())
                for i, name in enumerate(self.lang_names)}

    # -- loading ------------------------------------------------------------
    @classmethod
    def from_repo_db(cls, db_path, use_cache=True):
        db_path = Path(os.path.expanduser(str(db_path)))
        stat = db_path.stat()
        key = hashlib.sha256(
            f"v2|{db_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
            .encode()).hexdigest()[:16]
        cache = Path.home() / ".cache" / "bacalima" / f"lexicon-{key}.pkl"
        if use_cache and cache.exists():
            with open(cache, "rb") as f:
                d = pickle.load(f)
            return cls(**d)
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        words, lang_names, lang_codes, rows, lengths = [], [], [], [], []
        id_to_token, token_to_id = [], {}
        seen = set()
        skipped = 0
        for word, lang, phoneme_str in con.execute(
                "select word, language, phoneme_str from entries order by id"):
            if " " in word:  # phrase entries, not words
                skipped += 1
                continue
            phon = canonical_seq(phoneme_str.split())
            if not phon or len(phon) > MAX_PHONEMES:
                skipped += 1
                continue
            ids = []
            for tok in phon:
                if tok not in token_to_id:
                    token_to_id[tok] = len(id_to_token)
                    id_to_token.append(tok)
                ids.append(token_to_id[tok])
            dedupe_key = (word, lang, bytes(ids))
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            if lang not in lang_names:
                lang_names.append(lang)
            words.append(word)
            lang_codes.append(lang_names.index(lang))
            row = np.full(MAX_PHONEMES, PAD, dtype=np.uint8)
            row[:len(ids)] = ids
            rows.append(row)
            lengths.append(len(ids))
        con.close()
        d = dict(words=words, lang_names=lang_names,
                 lang_codes=np.array(lang_codes, dtype=np.uint8),
                 matrix=np.array(rows, dtype=np.uint8),
                 lengths=np.array(lengths, dtype=np.uint8),
                 id_to_token=id_to_token, skipped=skipped)
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with open(cache, "wb") as f:
                pickle.dump(d, f, protocol=4)
        return cls(**d)

    # -- nearest ------------------------------------------------------------
    def nearest(self, query, k=10, lang_weights=None, max_len_diff=None,
                per_lang_k=None):
        """query: tuple of canonical phonemes.

        lang_weights: {lang: penalty} restricts to those languages;
        None means every language at zero penalty (code-switch poem mode).
        per_lang_k: return up to that many per language (merged, sorted)
        instead of k overall, so a big lexicon (DE 839k) cannot crowd
        another language out of the candidate set entirely.
        """
        query = tuple(query)
        cache_key = (query, k,
                     tuple(sorted(lang_weights.items())) if lang_weights else None,
                     max_len_diff, per_lang_k)
        if cache_key in self._nearest_cache:
            return self._nearest_cache[cache_key]
        if max_len_diff is None:
            max_len_diff = 2  # wider pools cost seconds and rarely win; see FEASIBILITY.md
        lo = max(1, len(query) - max_len_diff)
        hi = len(query) + max_len_diff
        start = int(np.searchsorted(self.lengths, lo))
        end = int(np.searchsorted(self.lengths, hi, side="right"))
        if end <= start:
            return []
        penalty = None
        if lang_weights is None:
            idx = np.arange(start, end)
            cand = self.matrix[start:end]
            lens = self.lengths[start:end].astype(int)
        else:
            allowed = np.zeros(end - start, dtype=bool)
            penalty = np.zeros(end - start, dtype=np.float32)
            for lang, w in lang_weights.items():
                if lang in self.lang_names:
                    m = self.lang_codes[start:end] == self.lang_names.index(lang)
                    allowed |= m
                    penalty[m] = w
            local = np.nonzero(allowed)[0]
            if len(local) == 0:
                return []
            idx = start + local
            cand = self.matrix[idx]
            lens = self.lengths[idx].astype(int)
            penalty = penalty[local]
        maxlen = int(lens.max())
        cand = cand[:, :maxlen]
        n = len(idx)
        prev = np.empty((n, maxlen + 1), dtype=np.float32)
        prev[:] = np.arange(maxlen + 1, dtype=np.float32) * INDEL
        cur = np.empty_like(prev)
        sub = np.empty((n, maxlen), dtype=np.float32)
        tmp1 = np.empty(n, dtype=np.float32)
        tmp2 = np.empty(n, dtype=np.float32)
        for i, tok in enumerate(query, 1):
            qid = self.token_to_id.get(tok, PAD)
            np.take(self._cost[qid], cand, out=sub)
            cur[:, 0] = i * INDEL
            for j in range(1, maxlen + 1):
                np.add(prev[:, j], INDEL, out=tmp1)
                np.add(cur[:, j - 1], INDEL, out=tmp2)
                np.minimum(tmp1, tmp2, out=tmp1)
                np.add(prev[:, j - 1], sub[:, j - 1], out=tmp2)
                np.minimum(tmp1, tmp2, out=cur[:, j])
            prev, cur = cur, prev
        dist = prev[np.arange(n), lens]
        if penalty is not None:
            dist = dist + penalty
        if per_lang_k:
            chosen = []
            codes = self.lang_codes[idx]
            for code in np.unique(codes):
                local = np.nonzero(codes == code)[0]
                take = min(len(local), per_lang_k * 4)
                part = local[np.argpartition(dist[local], take - 1)[:take]]
                chosen.extend(part.tolist())
            top = np.array(sorted(set(chosen), key=lambda t: dist[t]))
            limit = per_lang_k * len(self.lang_names)
            per_lang_seen = {}
        else:
            take = min(n, max(k * 6, 60))
            top = np.argpartition(dist, take - 1)[:take]
            top = top[np.argsort(dist[top])]
            limit = k
            per_lang_seen = None
        out, seen_words = [], set()
        for t in top:
            entry = int(idx[t])
            word, lang = self.words[entry], self.lang_names[self.lang_codes[entry]]
            if (word, lang) in seen_words:
                continue
            if per_lang_seen is not None:
                if per_lang_seen.get(lang, 0) >= per_lang_k:
                    continue
                per_lang_seen[lang] = per_lang_seen.get(lang, 0) + 1
            seen_words.add((word, lang))
            phon = tuple(self.id_to_token[x]
                         for x in self.matrix[entry, :self.lengths[entry]])
            out.append({"word": word, "lang": lang, "ipa": " ".join(phon),
                        "phonemes": phon, "cost": round(float(dist[t]), 3)})
            if len(out) >= limit:
                break
        self._nearest_cache[cache_key] = out
        return out

    # -- tiling -------------------------------------------------------------
    def tile(self, stream, word_penalty=0.35, switch_penalty=0.5,
             lang_weights=None, max_span=8, min_span=2,
             invented_per_phoneme=0.55):
        """tile a phoneme stream into words (dp over spans).

        a span may also render as invented spelling at
        invented_per_phoneme * span_len, so gibberish is never forced
        into a real word that does not sound like it.
        returns {words: [{word|None, lang|None, span, cost, spelling}],
                 total_cost}
        """
        stream = tuple(stream)
        n = len(stream)
        span_cache = {}  # repeated syllables tile once (mumble flow repeats)
        # state: position -> {last_lang: (cost, backpointer)}
        # backpointer: (prev_pos, prev_lang, item)
        states = [dict() for _ in range(n + 1)]
        states[0][None] = (0.0, None)
        for pos in range(n):
            if not states[pos]:
                continue
            for span_len in range(min_span, max_span + 1):
                end = pos + span_len
                if end > n:
                    break
                span = stream[pos:end]
                options = []
                if span not in span_cache:
                    span_cache[span] = self.nearest(
                        span, lang_weights=lang_weights,
                        max_len_diff=1, per_lang_k=3)
                for cand in span_cache[span]:
                    options.append((cand["cost"] + word_penalty,
                                    cand["word"], cand["lang"], cand["ipa"]))
                options.append((invented_per_phoneme * span_len + word_penalty,
                                None, None, " ".join(span)))
                for last_lang, (base_cost, _) in list(states[pos].items()):
                    for cost, word, lang, ipa in options:
                        switch = (switch_penalty
                                  if last_lang and lang and lang != last_lang
                                  else 0.0)
                        total = base_cost + cost + switch
                        cur = states[end].get(lang)
                        if cur is None or total < cur[0]:
                            item = {"word": word, "lang": lang,
                                    "span": [pos, end], "ipa": ipa,
                                    "cost": round(cost + switch, 3),
                                    "spelling": (word if word else
                                                 invented_spelling(span))}
                            states[end][lang] = (total, (pos, last_lang, item))
            # single-phoneme invented fallback so dp never dead-ends
            end = pos + 1
            span = stream[pos:end]
            for last_lang, (base_cost, _) in list(states[pos].items()):
                total = base_cost + invented_per_phoneme + word_penalty
                cur = states[end].get(None)
                if cur is None or total < cur[0]:
                    item = {"word": None, "lang": None, "span": [pos, end],
                            "ipa": " ".join(span),
                            "cost": round(invented_per_phoneme + word_penalty, 3),
                            "spelling": invented_spelling(span)}
                    states[end][None] = (total, (pos, last_lang, item))
        if not states[n]:
            return {"words": [], "total_cost": None}
        last_lang = min(states[n], key=lambda l: states[n][l][0])
        total, words, pos = states[n][last_lang][0], [], n
        while pos > 0:
            _, (prev_pos, prev_lang, item) = states[pos][last_lang]
            words.append(item)
            pos, last_lang = prev_pos, prev_lang
        words.reverse()
        return {"words": words, "total_cost": round(total, 3)}
