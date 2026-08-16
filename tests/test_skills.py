import re
import textwrap

import pytest

import skills


@pytest.fixture(autouse=True)
def _user_skills_dir(tmp_path, monkeypatch):
    """Point ~/.clicky/skills at a temp dir and start from an empty registry."""
    home = tmp_path / "home"
    (home / ".clicky" / "skills").mkdir(parents=True)
    monkeypatch.setattr(skills.Path, "home", staticmethod(lambda: home))
    monkeypatch.setattr(skills, "_loaded", [])
    return home / ".clicky" / "skills"


def _write_skill(directory, filename, body):
    path = directory / filename
    path.write_text(textwrap.dedent(body))
    return path


VALID_SKILL = """
    async def handler(manager, transcript):
        return "handled"

    SKILL = {
        "name": "Test Skill",
        "trigger": r"(magic ?word)",
        "handler": handler,
    }
"""


class TestUserSkillsDir:
    def test_lives_under_home(self, _user_skills_dir):
        assert skills._user_skills_dir() == _user_skills_dir

    def test_is_created_by_load_all(self, _user_skills_dir):
        _user_skills_dir.rmdir()
        skills.load_all()
        assert _user_skills_dir.is_dir()


class TestLoadAll:
    def test_loads_bundled_skills(self):
        loaded = skills.load_all()
        assert any(s["name"] == "Self Mode" for s in loaded)

    def test_loads_user_skills(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        names = [s["name"] for s in skills.load_all()]
        assert "Test Skill" in names

    def test_compiles_the_trigger_and_defaults_the_description(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        skill = [s for s in skills.load_all() if s["name"] == "Test Skill"][0]
        assert skill["description"] == ""
        assert skill["_compiled"].search("say the MAGIC WORD now")

    def test_reload_replaces_the_registry_instead_of_appending(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        first = skills.load_all()
        second = skills.load_all()
        assert len(first) == len(second)

    def test_underscore_prefixed_modules_are_skipped(self, _user_skills_dir):
        # bundled __init__.py must not be imported as a skill
        assert all("_" != s["name"][0] for s in skills.load_all())

    def test_module_without_skill_dict_is_ignored(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "not_a_skill.py", "VALUE = 1\n")
        assert all(s["name"] != "not_a_skill" for s in skills.load_all())

    def test_skill_dict_missing_required_keys_is_ignored(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "partial.py",
                     'SKILL = {"name": "Partial", "trigger": "x"}\n')
        assert all(s["name"] != "Partial" for s in skills.load_all())

    def test_broken_module_does_not_break_loading(self, _user_skills_dir, capsys):
        _write_skill(_user_skills_dir, "broken.py", "raise RuntimeError('boom')\n")
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        names = [s["name"] for s in skills.load_all()]
        assert "Test Skill" in names
        assert "failed to load" in capsys.readouterr().out

    def test_invalid_trigger_regex_is_skipped(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "bad_regex.py", """
            async def handler(manager, transcript):
                return ""

            SKILL = {"name": "Bad Regex", "trigger": "([unclosed", "handler": handler}
        """)
        assert all(s["name"] != "Bad Regex" for s in skills.load_all())


class TestMatch:
    def test_returns_the_matching_skill(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        skills.load_all()
        assert skills.match("please say the magic word")["name"] == "Test Skill"

    def test_matching_is_case_insensitive(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        skills.load_all()
        assert skills.match("MAGICWORD") is not None

    def test_no_match_returns_none(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        skills.load_all()
        assert skills.match("what is on my screen") is None

    def test_empty_registry_matches_nothing(self):
        assert skills.match("magic word") is None

    def test_first_registered_skill_wins(self, _user_skills_dir):
        skills._loaded = [
            {"name": "A", "_compiled": re.compile("word")},
            {"name": "B", "_compiled": re.compile("word")},
        ]
        assert skills.match("word")["name"] == "A"


class TestListSkills:
    def test_returns_a_copy(self, _user_skills_dir):
        _write_skill(_user_skills_dir, "magic.py", VALID_SKILL)
        skills.load_all()
        listed = skills.list_skills()
        listed.clear()
        assert skills.list_skills() != []
