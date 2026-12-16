"""bacalima — gibberish dictation / phoneme engine. see SPEC.md."""
from .lexicon import Lexicon
from .phonemes import canonical, edit_distance, invented_spelling, parse_phonemes

__all__ = ["Lexicon", "canonical", "edit_distance", "invented_spelling",
           "parse_phonemes", "transcribe"]


def transcribe(*args, **kwargs):
    from .audio import transcribe as _transcribe
    return _transcribe(*args, **kwargs)
