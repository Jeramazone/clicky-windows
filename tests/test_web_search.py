import asyncio
from datetime import datetime

import httpx
import pytest

from ai import web_search


class TestExpandQuery:
    def test_plain_question_keeps_only_a_keyword_variant(self):
        queries = web_search._expand_query("what is the capital of France")
        assert queries[0] == "what is the capital of France"
        assert queries[1] == "capital france"

    def test_query_without_stopwords_is_not_duplicated(self):
        assert web_search._expand_query("kubernetes ingress tls") == [
            "kubernetes ingress tls"
        ]

    def test_recency_queries_get_the_current_year_appended(self):
        year = str(datetime.now().year)
        queries = web_search._expand_query("best python web framework")
        assert len(queries) == 2
        assert queries[1].endswith(year)

    def test_who_is_queries_get_a_keyword_plus_year_variant(self):
        year = str(datetime.now().year)
        queries = web_search._expand_query("who is the prime minister of India")
        assert queries[1] == f"prime minister india {year}"

    def test_year_is_not_duplicated_when_already_present(self):
        queries = web_search._expand_query("latest python release 2025")
        assert queries[1].count("2025") == 1

    def test_at_most_two_queries(self):
        assert len(web_search._expand_query("what is the best latest top thing now")) <= 2

    def test_blank_query(self):
        assert web_search._expand_query("   ") == [""]


class TestNormalizeDdgUrl:
    def test_direct_url_is_returned_as_is(self):
        assert web_search._normalize_ddg_url("https://example.com/a") == "https://example.com/a"

    def test_protocol_relative_url_is_upgraded(self):
        assert web_search._normalize_ddg_url("//example.com") == "https://example.com"

    def test_redirect_wrapper_is_unwrapped(self):
        href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage%3Fa%3D1"
        assert web_search._normalize_ddg_url(href) == "https://example.com/page?a=1"

    def test_redirect_wrapper_without_a_target_keeps_the_absolute_url(self):
        assert (web_search._normalize_ddg_url("//duckduckgo.com/l/?rut=abc")
                == "https://duckduckgo.com/l/?rut=abc")

    def test_relative_redirect_wrapper_without_a_target_is_dropped(self):
        assert web_search._normalize_ddg_url("/l/?rut=abc") == ""

    def test_relative_non_http_url_is_dropped(self):
        assert web_search._normalize_ddg_url("/settings") == ""


class TestStripHtml:
    def test_tags_are_removed_and_entities_decoded(self):
        assert web_search._strip_html("<b>Caf&eacute;</b>  guide") == "Café guide"

    def test_empty_fragment(self):
        assert web_search._strip_html("") == ""


class TestHtmlToText:
    def test_prefers_article_content(self):
        html = "<html><body><nav>skip me</nav><article><p>Real content</p></article></body></html>"
        assert web_search._html_to_text(html) == "Real content"

    def test_prefers_main_when_no_article(self):
        html = "<body><header>nav</header><main>Main body</main></body>"
        assert web_search._html_to_text(html) == "Main body"

    def test_falls_back_to_body(self):
        assert web_search._html_to_text("<body><p>Body text</p></body>") == "Body text"

    def test_falls_back_to_the_whole_document(self):
        assert web_search._html_to_text("<p>Fragment</p>") == "Fragment"

    def test_scripts_and_styles_are_removed(self):
        html = ("<body><script>var a = 1;</script><style>p{color:red}</style>"
                "<noscript>enable js</noscript><p>Visible</p></body>")
        assert web_search._html_to_text(html) == "Visible"

    def test_entities_are_unescaped_and_whitespace_collapsed(self):
        html = "<body><p>caf&eacute;   &amp;\n\ncake</p></body>"
        assert web_search._html_to_text(html) == "café & cake"


class TestTruncate:
    def test_short_text_is_untouched(self):
        assert web_search._truncate("abc", 10) == "abc"

    def test_long_text_is_ellipsised_within_the_limit(self):
        out = web_search._truncate("abcdefghij", 5)
        assert out == "abcd…"
        assert len(out) == 5


class TestBuildSearchContext:
    def test_wraps_results_with_citation_instructions(self):
        out = web_search.build_search_context("[1] Title — https://example.com\nbody")
        assert "Web Search Results" in out
        assert "[End of search results]" in out
        assert "https://example.com" in out

    @pytest.mark.parametrize("results", ["", "   \n"])
    def test_blank_results_produce_nothing(self, results):
        assert web_search.build_search_context(results) == ""


class TestSearch:
    def test_blank_query_short_circuits(self, monkeypatch):
        async def fail(*_a, **_k):
            raise AssertionError("no network call expected")

        monkeypatch.setattr(web_search, "_free_deep_search", fail)
        assert asyncio.run(web_search.search("   ")) == ""

    def test_free_path_is_used_without_a_tavily_key(self, monkeypatch):
        seen = {}

        async def fake_free(query, max_results):
            seen.update(query=query, max_results=max_results)
            return "free results"

        monkeypatch.setattr(web_search, "_free_deep_search", fake_free)
        assert asyncio.run(web_search.search("  python news  ", max_results=2)) == "free results"
        assert seen == {"query": "python news", "max_results": 2}

    def test_tavily_path_is_used_when_configured(self, monkeypatch):
        monkeypatch.setattr(web_search.cfg, "tavily_api_key", "t-key")

        async def fake_tavily(query, max_results):
            return "tavily results"

        monkeypatch.setattr(web_search, "_tavily", fake_tavily)
        assert asyncio.run(web_search.search("python news")) == "tavily results"

    def test_tavily_failure_falls_back_to_the_free_path(self, monkeypatch):
        monkeypatch.setattr(web_search.cfg, "tavily_api_key", "t-key")

        async def boom(query, max_results):
            raise httpx.ConnectError("tavily down")

        async def fake_free(query, max_results):
            return "free results"

        monkeypatch.setattr(web_search, "_tavily", boom)
        monkeypatch.setattr(web_search, "_free_deep_search", fake_free)
        assert asyncio.run(web_search.search("python news")) == "free results"


class TestTavily:
    def _install(self, monkeypatch, payload):
        sent = {}

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return payload

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                return False

            async def post(self, url, json=None):
                sent.update(url=url, json=json)
                return FakeResponse()

        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: FakeClient())
        return sent

    def test_summary_and_numbered_sources(self, monkeypatch):
        monkeypatch.setattr(web_search.cfg, "tavily_api_key", "t-key")
        sent = self._install(monkeypatch, {
            "answer": "Paris is the capital.",
            "results": [
                {"title": "Wikipedia", "url": "https://w.org", "raw_content": "long text"},
                {"title": "Britannica", "url": "https://b.com", "content": "short text"},
            ],
        })
        out = asyncio.run(web_search._tavily("capital of France", 2))
        assert out.startswith("Summary: Paris is the capital.")
        assert "[1] Wikipedia — https://w.org\nlong text" in out
        assert "[2] Britannica — https://b.com\nshort text" in out
        assert sent["json"]["api_key"] == "t-key"
        assert sent["json"]["max_results"] == 2

    def test_page_bodies_are_capped(self, monkeypatch):
        monkeypatch.setattr(web_search.cfg, "tavily_api_key", "t-key")
        self._install(monkeypatch, {
            "results": [{"title": "T", "url": "u",
                         "raw_content": "x" * (web_search.PAGE_CHAR_BUDGET + 500)}],
        })
        out = asyncio.run(web_search._tavily("q", 1))
        assert out.count("x") == web_search.PAGE_CHAR_BUDGET

    def test_no_results_yields_empty_string(self, monkeypatch):
        monkeypatch.setattr(web_search.cfg, "tavily_api_key", "t-key")
        self._install(monkeypatch, {})
        assert asyncio.run(web_search._tavily("q", 3)) == ""


class TestFetchText:
    class _Response:
        def __init__(self, status_code=200, ctype="text/html", text="<body>ok</body>"):
            self.status_code = status_code
            self.headers = {"content-type": ctype}
            self.text = text

    class _Client:
        def __init__(self, response):
            self._response = response

        async def get(self, url):
            if isinstance(self._response, Exception):
                raise self._response
            return self._response

    def test_html_is_converted_to_text(self):
        client = self._Client(self._Response())
        assert asyncio.run(web_search._fetch_text(client, "https://example.com")) == "ok"

    def test_http_error_is_swallowed(self):
        client = self._Client(self._Response(status_code=404))
        assert asyncio.run(web_search._fetch_text(client, "https://example.com")) == ""

    def test_non_text_content_type_is_skipped(self):
        client = self._Client(self._Response(ctype="application/pdf"))
        assert asyncio.run(web_search._fetch_text(client, "https://example.com")) == ""

    def test_transport_error_is_swallowed(self):
        client = self._Client(httpx.ConnectError("dns"))
        assert asyncio.run(web_search._fetch_text(client, "https://example.com")) == ""


class TestFreeDeepSearch:
    def test_dedupes_hits_and_numbers_pages(self, monkeypatch):
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _NoopClient())

        async def fake_ddg(_client, query):
            return [("First", "https://a.com"), ("Dup", "https://a.com"),
                    ("Second", "https://b.com")]

        async def fake_fetch(_client, url):
            return {"https://a.com": "alpha body", "https://b.com": ""}[url]

        monkeypatch.setattr(web_search, "_ddg_html_search", fake_ddg)
        monkeypatch.setattr(web_search, "_fetch_text", fake_fetch)

        out = asyncio.run(web_search._free_deep_search("what is alpha", 2))
        assert out == "[1] First — https://a.com\nalpha body"

    def test_no_hits_returns_empty_string(self, monkeypatch):
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _NoopClient())

        async def no_hits(_client, query):
            return []

        monkeypatch.setattr(web_search, "_ddg_html_search", no_hits)
        assert asyncio.run(web_search._free_deep_search("anything", 3)) == ""

    def test_failing_searches_and_fetches_are_tolerated(self, monkeypatch):
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _NoopClient())

        async def flaky_ddg(_client, query):
            if query == "what is alpha":
                raise httpx.ConnectError("blocked")
            return [("Second", "https://b.com")]

        async def flaky_fetch(_client, url):
            raise httpx.ReadTimeout("slow")

        monkeypatch.setattr(web_search, "_ddg_html_search", flaky_ddg)
        monkeypatch.setattr(web_search, "_fetch_text", flaky_fetch)
        assert asyncio.run(web_search._free_deep_search("what is alpha", 2)) == ""


class _NoopClient:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False


class TestDdgHtmlSearch:
    def test_uses_the_ddgs_package_when_installed(self, monkeypatch):
        import sys
        import types

        class DDGS:
            def text(self, query, max_results=None, region=None):
                return [
                    {"title": "One", "href": "https://one.com"},
                    {"title": "Two", "url": "https://two.com"},
                    {"title": "", "href": "https://skipped.com"},
                ]

        monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=DDGS))
        hits = asyncio.run(web_search._ddg_html_search(None, "query"))
        assert hits == [("One", "https://one.com"), ("Two", "https://two.com")]

    def test_ddgs_failure_returns_no_hits(self, monkeypatch):
        import sys
        import types

        class DDGS:
            def text(self, *_a, **_k):
                raise RuntimeError("rate limited")

        monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=DDGS))
        assert asyncio.run(web_search._ddg_html_search(None, "query")) == []

    def test_falls_back_to_scraping_when_ddgs_is_missing(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "ddgs", None)
        html = ('<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fx.com">'
                '<b>X</b> site</a>')

        class FakeClient:
            async def post(self, url, data=None):
                return type("R", (), {"status_code": 200, "text": html})()

        hits = asyncio.run(web_search._ddg_html_search(FakeClient(), "query"))
        assert hits == [("X site", "https://x.com")]

    def test_scrape_fallback_handles_a_blocked_response(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "ddgs", None)

        class FakeClient:
            async def post(self, url, data=None):
                return type("R", (), {"status_code": 202, "text": ""})()

        assert asyncio.run(web_search._ddg_html_search(FakeClient(), "query")) == []
