import pytest

from tutor_features import code_mode


class TestIsCodeWindow:
    @pytest.mark.parametrize(
        "title",
        [
            "main.py - clicky - Visual Studio Code",
            "VS Code",
            "clicky — Cursor",
            "MyProject [~/dev] - IntelliJ IDEA",
            "app.py - PyCharm",
            "index.ts - WebStorm",
            "Android Studio",
            "Xcode",
            "notes - Sublime Text",
            "config - Notepad++",
            "emacs@localhost",
            "~/dev/main.rs - nvim",
            "project - Zed",
            "workspace - Eclipse",
            "server.go — some editor",
            "Main.java - editor",
            "app.tsx - editor",
        ],
    )
    def test_ide_titles(self, title):
        assert code_mode.is_code_window(title) is True

    @pytest.mark.parametrize(
        "title",
        [
            "",
            "YouTube — Google Chrome",
            "Calculator",
            "Inbox - Outlook",
            "Adobe Premiere Pro - project.prproj",
        ],
    )
    def test_non_ide_titles(self, title):
        assert code_mode.is_code_window(title) is False

    def test_detection_is_case_insensitive(self):
        assert code_mode.is_code_window("PYCHARM") is True


class TestPromptAddendum:
    def test_mentions_code_context_and_is_prependable(self):
        addendum = code_mode.code_system_prompt_addendum()
        assert addendum.startswith("\n\n")
        assert "CODE CONTEXT" in addendum
        assert "IDE/editor" in addendum

    def test_is_stable_across_calls(self):
        assert code_mode.code_system_prompt_addendum() == code_mode.code_system_prompt_addendum()
