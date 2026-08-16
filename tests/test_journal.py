import time

import pytest

from tutor_features import journal


@pytest.fixture(autouse=True)
def _fresh_db(isolated_env):
    """isolated_env repoints LOCALAPPDATA, so every test gets an empty db."""
    assert journal._db_path().parent == isolated_env / "Clicky"


def _log(question="What is a variable?", answer="A named box for a value.", **kw):
    return journal.log_qa(question, answer, **kw)


class TestDbPath:
    def test_directory_is_created_on_demand(self, isolated_env):
        path = journal._db_path()
        assert path.parent.is_dir()
        assert path.name == "journal.db"

    def test_falls_back_to_home_without_localappdata(self, monkeypatch):
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        assert journal._db_path().parent.name == "Clicky"


class TestLogQa:
    def test_returns_row_id_and_persists_fields(self):
        rid = _log(app_key="VS Code", window_title="main.py - VS Code",
                   provider="claude", model="claude-sonnet-4-6", tags="python")
        assert rid > 0
        entries = journal.entries_all()
        assert len(entries) == 1
        entry = entries[0]
        assert entry["question"] == "What is a variable?"
        assert entry["answer"] == "A named box for a value."
        assert entry["app_key"] == "VS Code"
        assert entry["provider"] == "claude"
        assert entry["model"] == "claude-sonnet-4-6"
        assert entry["tags"] == "python"
        assert entry["streak"] == 0

    def test_strips_whitespace(self):
        _log(question="  spaced?  ", answer="  yes  ")
        entry = journal.entries_all()[0]
        assert entry["question"] == "spaced?"
        assert entry["answer"] == "yes"

    @pytest.mark.parametrize(
        "question, answer",
        [("", "answer"), ("question", ""), ("   ", "answer"), ("question", "   ")],
    )
    def test_blank_question_or_answer_is_rejected(self, question, answer):
        assert journal.log_qa(question, answer) == -1
        assert journal.entries_all() == []

    def test_first_review_is_scheduled_a_day_out(self):
        rid = _log()
        entry = journal.entries_all()[0]
        assert entry["id"] == rid
        assert entry["next_review_at"] == pytest.approx(time.time() + 86400, abs=30)


class TestQueries:
    def test_entries_since_filters_by_age(self):
        _log(question="recent?", answer="yes")
        assert len(journal.entries_since(3600)) == 1
        assert journal.entries_since(0) == []

    def test_newest_entry_comes_first(self):
        _log(question="first?", answer="a")
        time.sleep(0.01)
        _log(question="second?", answer="b")
        assert [e["question"] for e in journal.entries_all()] == ["second?", "first?"]

    def test_entries_today_and_this_week(self):
        _log()
        assert len(journal.entries_today()) == 1
        assert len(journal.entries_this_week()) == 1

    def test_empty_db_returns_empty_lists(self):
        assert journal.entries_all() == []
        assert journal.entries_today() == []
        assert journal.entries_this_week() == []
        assert journal.due_for_review() == []


class TestSpacedRepetition:
    def _make_due(self, rid, seconds_overdue=60):
        with journal._connect() as conn:
            conn.execute("UPDATE entries SET next_review_at = ? WHERE id = ?",
                         (time.time() - seconds_overdue, rid))

    def test_only_overdue_entries_are_pulled(self):
        rid = _log(question="due?", answer="a")
        _log(question="not due?", answer="b")
        assert journal.due_for_review() == []
        self._make_due(rid)
        due = journal.due_for_review()
        assert [e["question"] for e in due] == ["due?"]

    def test_limit_is_respected(self):
        for i in range(4):
            rid = _log(question=f"q{i}?", answer="a")
            self._make_due(rid, seconds_overdue=100 - i)
        assert len(journal.due_for_review(limit=2)) == 2

    def test_correct_answer_extends_the_interval(self):
        rid = _log()
        journal.mark_reviewed(rid, correct=True)
        entry = journal.entries_all()[0]
        assert entry["streak"] == 1
        expected = journal._INTERVALS_DAYS[1] * 86400
        assert entry["next_review_at"] == pytest.approx(time.time() + expected, abs=30)

    def test_streak_saturates_at_the_longest_interval(self):
        rid = _log()
        for _ in range(len(journal._INTERVALS_DAYS) + 3):
            journal.mark_reviewed(rid, correct=True)
        entry = journal.entries_all()[0]
        longest = journal._INTERVALS_DAYS[-1] * 86400
        assert entry["next_review_at"] == pytest.approx(time.time() + longest, abs=30)

    def test_wrong_answer_resets_streak_and_reviews_tomorrow(self):
        rid = _log()
        journal.mark_reviewed(rid, correct=True)
        journal.mark_reviewed(rid, correct=True)
        journal.mark_reviewed(rid, correct=False)
        entry = journal.entries_all()[0]
        assert entry["streak"] == 0
        assert entry["next_review_at"] == pytest.approx(time.time() + 86400, abs=30)

    def test_unknown_entry_is_a_no_op(self):
        journal.mark_reviewed(9999, correct=True)
        assert journal.entries_all() == []


class TestSummarise:
    def test_empty_list_mentions_the_header(self):
        assert journal.summarise([], header="Today: ") == "Today: Nothing logged yet."

    def test_lists_questions_with_timestamps(self):
        _log(question="What is a list?", answer="An ordered collection.")
        text = journal.summarise(journal.entries_all(), header="Today:\n")
        assert "Today:" in text
        assert "What is a list?" in text
        assert text.count("•") == 1

    def test_caps_at_ten_entries_and_reports_the_remainder(self):
        entries = [{"created_at": time.time(), "question": f"q{i}"} for i in range(13)]
        text = journal.summarise(entries)
        assert text.count("•") == 10
        assert "…and 3 more." in text

    def test_long_questions_are_truncated(self):
        long_q = "x" * 200
        text = journal.summarise([{"created_at": time.time(), "question": long_q}])
        assert "x" * 80 in text
        assert "x" * 81 not in text
