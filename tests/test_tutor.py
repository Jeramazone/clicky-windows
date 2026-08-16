import pytest

import tutor


class TestAppKey:
    @pytest.mark.parametrize(
        "title, expected",
        [
            ("Premiere Pro - project.prproj", "project.prproj"),
            ("YouTube — Google Chrome", "Google Chrome"),
            ("main.py - clicky - Visual Studio Code", "Visual Studio Code"),
            ("Notepad", "Notepad"),
            ("  Calculator  ", "Calculator"),
        ],
    )
    def test_takes_rightmost_chunk(self, title, expected):
        assert tutor.app_key(title) == expected

    def test_empty_title_is_desktop(self):
        assert tutor.app_key("") == "desktop"
        assert tutor.app_key("   ") == "desktop"

    def test_result_is_capped_at_48_chars(self):
        assert len(tutor.app_key("x" * 200)) == 48

    def test_separator_without_surrounding_spaces_is_not_split(self):
        assert tutor.app_key("build-tool") == "build-tool"


class TestLocateQueries:
    @pytest.mark.parametrize(
        "query",
        [
            "where is the search bar?",
            "Where do I click to save?",
            "how do i find the settings menu",
            "point at the address bar",
            "show me where the toolbar is",
            "click the blue button",
            "find the export option",
            "locate the terminal panel",
            "highlight the tab bar",
        ],
    )
    def test_locate_phrases(self, query):
        assert tutor.is_locate(query) is True

    @pytest.mark.parametrize(
        "query",
        ["what is on my screen?", "explain this code", "summarise the document"],
    )
    def test_non_locate_phrases(self, query):
        assert tutor.is_locate(query) is False


class TestMultistepQueries:
    @pytest.mark.parametrize(
        "query",
        [
            "how do i export a video",
            "how to install python",
            "How do I set up a virtual environment",
            "how to setup ollama",
            "how do i deploy this app",
        ],
    )
    def test_multistep_phrases(self, query):
        assert tutor.is_multistep(query) is True

    @pytest.mark.parametrize("query", ["how do i click save", "where is the menu"])
    def test_non_multistep_phrases(self, query):
        assert tutor.is_multistep(query) is False


class TestNextAndStop:
    @pytest.mark.parametrize(
        "query",
        ["next", "  Next.", "continue", "go on", "keep going", "what's next?", "whats next"],
    )
    def test_next_phrases(self, query):
        assert tutor.is_next(query) is True

    @pytest.mark.parametrize("query", ["", "next step please", "and then continue"])
    def test_non_next_phrases(self, query):
        assert tutor.is_next(query) is False

    @pytest.mark.parametrize(
        "query", ["stop", "Quit!", "cancel", "never mind", "nevermind."]
    )
    def test_stop_phrases(self, query):
        assert tutor.is_stop(query) is True

    @pytest.mark.parametrize("query", ["", "stop the video", "do not cancel"])
    def test_non_stop_phrases(self, query):
        assert tutor.is_stop(query) is False

    def test_none_is_tolerated(self):
        assert tutor.is_next(None) is False
        assert tutor.is_stop(None) is False


class TestRepeat:
    @pytest.mark.parametrize(
        "query",
        ["repeat", "say that again", "say it again", "say again", "once more", "what did you say?"],
    )
    def test_repeat_phrases(self, query):
        assert tutor.is_repeat(query) is True

    @pytest.mark.parametrize("query", ["", "repeat the last step slowly", "again"])
    def test_non_repeat_phrases(self, query):
        assert tutor.is_repeat(query) is False


class TestJournalQueries:
    @pytest.mark.parametrize(
        "query",
        ["what did i learn today", "What have I learned so far?", "what did i asked today"],
    )
    def test_today(self, query):
        assert tutor.is_journal_today(query) is True

    @pytest.mark.parametrize(
        "query",
        ["what did i learn this week", "what have i learned recently",
         "what did i learn in the past week"],
    )
    def test_week(self, query):
        assert tutor.is_journal_week(query) is True

    def test_today_is_not_week(self):
        assert tutor.is_journal_week("what did i learn today") is False

    def test_week_is_not_today(self):
        assert tutor.is_journal_today("what did i learn this week") is False

    def test_empty_input(self):
        assert tutor.is_journal_today("") is False
        assert tutor.is_journal_week(None) is False


class TestQuizReview:
    @pytest.mark.parametrize(
        "query",
        ["quiz me", "review me on what i learned", "test me on my notes", "Quiz me please"],
    )
    def test_quiz_phrases(self, query):
        assert tutor.is_quiz_review(query) is True

    @pytest.mark.parametrize("query", ["", "what is a quiz", "review this code"])
    def test_non_quiz_phrases(self, query):
        assert tutor.is_quiz_review(query) is False


class TestIdentityQuestions:
    @pytest.mark.parametrize(
        "query",
        [
            "who is Ada Lovelace",
            "Who are the Beatles?",
            "tell me about Kubernetes",
            "what is Rust used for",
            "what does Docker do",
            "info about Linus Torvalds",
            "how old is Python",
        ],
    )
    def test_identity_phrases(self, query):
        assert tutor.is_identity_question(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "",
            "who is on my screen",
            "what is this",
            "what is that button",
            "what is going on",
            "what is happening here",
            "what is the screen showing",
            "who am I",
            "where is the search bar",
        ],
    )
    def test_screen_referring_phrases_are_not_identity(self, query):
        assert tutor.is_identity_question(query) is False

    def test_leading_whitespace_is_stripped(self):
        assert tutor.is_identity_question("   who is Grace Hopper") is True


class TestPrivacyGuard:
    @pytest.mark.parametrize(
        "title",
        [
            "KeePass - Database.kdbx",
            "Bitwarden Web Vault",
            "1Password",
            "LastPass",
            "Sign in - Google Accounts",
            "Login | Example Bank",
            "Google Authenticator",
            "Online Banking",
            "Change your password",
            "AWS credential store",
            "secret notes",
        ],
    )
    def test_sensitive_titles(self, title):
        assert tutor.is_sensitive_window(title) is True

    @pytest.mark.xfail(
        reason="blocklist matches whole words only: '.env' is preceded by a "
               "non-word char so \\b never matches, and 'credentials' is not "
               "covered by the singular 'credential' alternative",
        strict=True,
    )
    @pytest.mark.parametrize("title", [".env - clicky - VS Code", "AWS credentials"])
    def test_known_blocklist_gaps(self, title):
        assert tutor.is_sensitive_window(title) is True

    @pytest.mark.parametrize(
        "title", ["", "YouTube — Google Chrome", "main.py - VS Code", "Calculator"]
    )
    def test_safe_titles(self, title):
        assert tutor.is_sensitive_window(title) is False


class TestActiveWindowTitle:
    def test_returns_empty_string_when_win32_is_unavailable(self):
        # ctypes.windll only exists on Windows; the helper must degrade quietly
        # instead of raising on other platforms.
        assert isinstance(tutor.active_window_title(), str)

    def test_reads_title_from_user32(self, monkeypatch):
        class FakeUser32:
            def GetForegroundWindow(self):
                return 42

            def GetWindowTextLengthW(self, hwnd):
                assert hwnd == 42
                return len("Notepad")

            def GetWindowTextW(self, hwnd, buf, size):
                buf.value = "Notepad"
                return len("Notepad")

        class FakeWindll:
            user32 = FakeUser32()

        monkeypatch.setattr(tutor.ctypes, "windll", FakeWindll(), raising=False)
        assert tutor.active_window_title() == "Notepad"

    def test_no_foreground_window(self, monkeypatch):
        class FakeUser32:
            def GetForegroundWindow(self):
                return 0

        class FakeWindll:
            user32 = FakeUser32()

        monkeypatch.setattr(tutor.ctypes, "windll", FakeWindll(), raising=False)
        assert tutor.active_window_title() == ""
