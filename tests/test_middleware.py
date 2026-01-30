from llm_extend.core import Context
from llm_extend.middleware.base import Middleware
from llm_extend.middleware.history import HistoryMiddleware


class TestMiddlewareBase:
    def test_should_run_with_explicit_flag(self):
        mw = _DummyMiddleware({"middleware": {"dummy": {}}})
        ctx = Context(raw_input="hello", flags={"dummy"})
        assert mw.should_run(ctx) is True

    def test_should_not_run_without_flag_or_autodetect(self):
        mw = _DummyMiddleware({"middleware": {"dummy": {}}})
        ctx = Context(raw_input="hello")
        assert mw.should_run(ctx) is False

    def test_should_run_with_autodetect(self):
        mw = _DummyMiddleware({"middleware": {"dummy": {"auto_detect": True}}})
        ctx = Context(raw_input="hello")
        # detect() returns False by default
        assert mw.should_run(ctx) is False

    def test_should_run_autodetect_with_custom_detect(self):
        mw = _AlwaysDetectMiddleware({"middleware": {"detect": {"auto_detect": True}}})
        ctx = Context(raw_input="hello")
        assert mw.should_run(ctx) is True

    def test_config_extraction(self):
        config = {"middleware": {"dummy": {"key": "value"}}}
        mw = _DummyMiddleware(config)
        assert mw.config == {"key": "value"}

    def test_missing_middleware_config(self):
        mw = _DummyMiddleware({})
        assert mw.config == {}


class TestHistoryMiddlewareDetection:
    def _make_mw(self):
        config = {
            "middleware": {
                "history": {"auto_detect": True, "recency": 0, "retrieval_k": 0}
            }
        }
        storage = _FakeStorage(recent=[], similar=[])
        return HistoryMiddleware(config, storage)

    def test_detects_earlier(self):
        mw = self._make_mw()
        ctx = Context(raw_input="what did we discuss earlier")
        assert mw.detect(ctx) is True

    def test_detects_remember(self):
        mw = self._make_mw()
        ctx = Context(raw_input="do you remember the api issue")
        assert mw.detect(ctx) is True

    def test_detects_you_said(self):
        mw = self._make_mw()
        ctx = Context(raw_input="you said something about caching")
        assert mw.detect(ctx) is True

    def test_detects_short_followup(self):
        mw = self._make_mw()
        ctx = Context(raw_input="why?")
        assert mw.detect(ctx) is True

    def test_no_detection_on_normal_prompt(self):
        mw = self._make_mw()
        ctx = Context(raw_input="explain how TCP works")
        assert mw.detect(ctx) is False


class TestHistoryMiddlewareProcess:
    def test_injects_history(self):
        history = [
            {"prompt": "what is python", "response": "A programming language"},
        ]
        config = {"middleware": {"history": {"recency": 1, "retrieval_k": 0}}}
        storage = _FakeStorage(recent=history, similar=[])
        mw = HistoryMiddleware(config, storage)

        ctx = Context(raw_input="tell me more", flags={"history"})
        result = mw.process(ctx)

        assert "Relevant conversation history:" in result.prompt
        assert "what is python" in result.prompt
        assert "A programming language" in result.prompt
        assert "Current question: tell me more" in result.prompt

    def test_empty_history_returns_raw_input(self):
        config = {"middleware": {"history": {"recency": 0, "retrieval_k": 0}}}
        storage = _FakeStorage(recent=[], similar=[])
        mw = HistoryMiddleware(config, storage)

        ctx = Context(raw_input="hello", flags={"history"})
        result = mw.process(ctx)
        assert result.prompt == "hello"

    def test_deduplicates_recent_and_similar(self):
        shared = {"prompt": "what is rust", "response": "A systems language"}
        config = {"middleware": {"history": {"recency": 5, "retrieval_k": 5}}}
        storage = _FakeStorage(recent=[shared], similar=[shared])
        mw = HistoryMiddleware(config, storage)

        ctx = Context(raw_input="tell me about rust", flags={"history"})
        result = mw.process(ctx)

        # should appear only once
        assert result.prompt.count("what is rust") == 1

    def test_history_stored_on_context(self):
        history = [{"prompt": "q", "response": "a"}]
        config = {"middleware": {"history": {"recency": 1, "retrieval_k": 0}}}
        storage = _FakeStorage(recent=history, similar=[])
        mw = HistoryMiddleware(config, storage)

        ctx = Context(raw_input="test", flags={"history"})
        result = mw.process(ctx)
        assert len(result.history) == 1
        assert result.history[0]["prompt"] == "q"


# --- Test helpers ---


class _DummyMiddleware(Middleware):
    name = "dummy"

    def process(self, ctx):
        return ctx


class _AlwaysDetectMiddleware(Middleware):
    name = "detect"

    def process(self, ctx):
        return ctx

    def detect(self, ctx):
        return True


class _FakeStorage:
    def __init__(self, recent, similar):
        self._recent = recent
        self._similar = similar

    def get_recent(self, k):
        return self._recent[:k]

    def search_similar(self, query, k):
        return self._similar[:k]
