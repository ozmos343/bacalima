"""discord poller units: detection, language dial, reply format. no network."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bacalima.discord_bot import (VOICE_FLAG, audio_attachment,
                                  format_reply, lang_weights_for)



class DiscordBot(unittest.TestCase):
    def test_voice_attachment_by_flag(self):
        msg = {"attachments": [{"filename": "voice-message.ogg", "flags": VOICE_FLAG,
                                "content_type": "audio/ogg", "url": "x"}]}
        assert audio_attachment(msg)["filename"] == "voice-message.ogg"


    def test_audio_upload_by_content_type(self):
        msg = {"attachments": [{"filename": "mumble.mp3", "flags": 0,
                                "content_type": "audio/mpeg", "url": "x"}]}
        assert audio_attachment(msg) is not None


    def test_text_and_images_ignored(self):
        assert audio_attachment({"attachments": []}) is None
        assert audio_attachment({"attachments": [
            {"filename": "cat.png", "flags": 0, "content_type": "image/png"}]}) is None
        assert audio_attachment({}) is None


    def test_lang_dial(self):
        assert lang_weights_for({}) == ({"en": 0.0}, "en")
        assert lang_weights_for({"content": "all"}) == (None, "all")
        assert lang_weights_for({"content": "de"}) == ({"de": 0.0}, "de")
        assert lang_weights_for({"content": "english"}) == ({"en": 0.0}, "en")
        assert lang_weights_for({"reactions": [
            {"emoji": {"name": "🇩🇪"}}]}) == ({"de": 0.0}, "de")
        # a caption that is not a dial word stays code-switch mode
        assert lang_weights_for({"content": "check this out"}) == ({"en": 0.0}, "en")


    def test_format_reply(self):
        result = {
            "spelling": "bakahleemuh sheeand",
            "ipa": "b a k ɑ h l i m ʌ ʃ i æ n d",
            "duration_ms": 3400,
            "segments": [{
                "tiling": {"words": [
                    {"spelling": "bike", "lang": "en"},
                    {"spelling": "osley", "lang": None}]},
                "nearest": [{"word": "michaelina", "lang": "en", "cost": 1.071}],
            }],
        }
        text = format_reply(result, "all")
        assert text.startswith("**bakahleemuh sheeand**")
        assert "tiling: bike osley" in text
        assert "michaelina 1.07" in text
        assert "3.4s" in text and len(text) <= 1900


    def test_format_reply_silence(self):
        text = format_reply({"spelling": "", "ipa": "", "duration_ms": 900,
                             "segments": []}, "all")
        assert "(silence)" in text


if __name__ == "__main__":
    unittest.main()
