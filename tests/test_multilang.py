import sys
import types

import pytest

from tutor_features import multilang


class TestScriptHeuristics:
    @pytest.mark.parametrize(
        "text, code",
        [
            ("मेरी स्क्रीन पर क्या है?", "hi"),
            ("আমার স্ক্রিনে কী আছে", "bn"),
            ("என் திரையில் என்ன இருக்கிறது", "ta"),
            ("నా స్క్రీన్ మీద ఏమి ఉంది", "te"),
            ("ما هو على شاشتي", "ar"),
            ("我的屏幕上有什么", "zh"),
            ("なにがありますか", "ja"),
            ("내 화면에 무엇이 있습니까", "ko"),
            ("что на моем экране", "ru"),
        ],
    )
    def test_non_latin_scripts_are_detected_without_langdetect(self, text, code):
        assert multilang.detect_language(text) == code

    @pytest.mark.xfail(
        reason="the Han check runs before the kana check, so Japanese text "
               "containing kanji is classified as Chinese",
        strict=True,
    )
    def test_japanese_with_kanji(self):
        assert multilang.detect_language("私の画面には何がありますか") == "ja"

    def test_script_detection_beats_langdetect(self, monkeypatch):
        # langdetect must never be consulted for non-Latin scripts
        def boom(*_args, **_kwargs):
            raise AssertionError("langdetect should not be called")

        monkeypatch.setitem(
            sys.modules, "langdetect",
            types.SimpleNamespace(detect=boom, DetectorFactory=types.SimpleNamespace(seed=0)),
        )
        assert multilang.detect_language("我的屏幕上有什么") == "zh"


class TestLatinScriptDetection:
    def test_empty_and_blank_default_to_english(self):
        assert multilang.detect_language("") == "en"
        assert multilang.detect_language("   ") == "en"

    def _fake_langdetect(self, code):
        return types.SimpleNamespace(
            detect=lambda _t: code,
            DetectorFactory=types.SimpleNamespace(seed=0),
        )

    def test_uses_langdetect_for_long_latin_text(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "langdetect", self._fake_langdetect("fr"))
        assert multilang.detect_language("qu'est-ce qu'il y a sur mon ecran") == "fr"

    def test_short_latin_text_is_not_sent_to_langdetect(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "langdetect", self._fake_langdetect("fr"))
        assert multilang.detect_language("bonjour") == "en"

    def test_regional_codes_are_reduced_to_base_language(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "langdetect", self._fake_langdetect("PT-BR"))
        assert multilang.detect_language("o que esta na minha tela agora") == "pt"

    def test_unsupported_language_falls_back_to_english(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "langdetect", self._fake_langdetect("sw"))
        assert multilang.detect_language("nini kwenye skrini yangu sasa") == "en"

    def test_langdetect_failure_falls_back_to_english(self, monkeypatch):
        def boom(_t):
            raise RuntimeError("no features in text")

        monkeypatch.setitem(
            sys.modules, "langdetect",
            types.SimpleNamespace(detect=boom,
                                  DetectorFactory=types.SimpleNamespace(seed=0)),
        )
        assert multilang.detect_language("some fairly long latin sentence") == "en"


class TestVoiceAndNameLookup:
    def test_known_language(self):
        assert multilang.voice_for("hi") == "hi-IN-MadhurNeural"
        assert multilang.name_for("hi") == "Hindi"

    def test_unknown_language_falls_back_to_english(self):
        assert multilang.voice_for("xx") == "en-US-AvaNeural"
        assert multilang.name_for("xx") == "English"

    def test_every_registry_entry_has_a_voice_and_name(self):
        for code in multilang._LANG_VOICE:
            assert multilang.voice_for(code)
            assert multilang.name_for(code)


class TestLanguageDirective:
    def test_english_adds_nothing(self):
        assert multilang.language_directive("en") == ""

    def test_non_english_names_the_language(self):
        directive = multilang.language_directive("es")
        assert "Spanish" in directive
        assert directive.startswith("\n\n")
        assert "MANDATORY" in directive

    def test_unknown_code_is_described_as_english(self):
        assert "English" in multilang.language_directive("xx")
