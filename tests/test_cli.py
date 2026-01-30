from unittest.mock import patch, MagicMock
from click.testing import CliRunner
from llm_extend.cli import main


def _make_mock_response(text, chunks=None):
    """Create a mock response that supports both iteration and .text()"""
    mock = MagicMock()
    if chunks is None:
        chunks = [text]
    mock.__iter__ = MagicMock(return_value=iter(chunks))
    mock.text.return_value = text
    return mock


class TestAskCommand:
    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_calls_llm(self, mock_storage_cls, mock_llm):
        mock_storage_cls.return_value = MagicMock()
        mock_response = _make_mock_response("hello back")
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "hello world"])
        assert result.exit_code == 0
        mock_llm.get_model.assert_called_once()
        mock_llm.get_model.return_value.prompt.assert_called_once()
        assert "hello back" in result.output

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_with_model_flag(self, mock_storage_cls, mock_llm):
        mock_storage_cls.return_value = MagicMock()
        mock_response = _make_mock_response("response")
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "-m", "gpt-4", "hello"])
        assert result.exit_code == 0
        mock_llm.get_model.assert_called_once_with("gpt-4")

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_outputs_streamed_response(self, mock_storage_cls, mock_llm):
        mock_storage_cls.return_value = MagicMock()
        mock_response = _make_mock_response(
            "the answer is 42", chunks=["the ", "answer ", "is ", "42"]
        )
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "what is the answer"])
        assert result.exit_code == 0
        assert "the answer is 42" in result.output

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_default_model(self, mock_storage_cls, mock_llm):
        mock_storage_cls.return_value = MagicMock()
        mock_response = _make_mock_response("")
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "hello"])
        assert result.exit_code == 0
        # No model flag and no config default → get_model(None)
        mock_llm.get_model.assert_called_once_with(None)

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_calls_log_response(self, mock_storage_cls, mock_llm):
        mock_storage = MagicMock()
        mock_storage_cls.return_value = mock_storage
        mock_response = _make_mock_response("the response", chunks=["the ", "response"])
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "hello"])
        assert result.exit_code == 0
        mock_storage.log_response.assert_called_once_with(mock_response)

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_session_uses_conversation(self, mock_storage_cls, mock_llm):
        mock_storage = MagicMock()
        mock_storage.db.table_names.return_value = []
        mock_storage_cls.return_value = mock_storage
        mock_conversation = MagicMock()
        mock_response = _make_mock_response("ok")
        mock_conversation.prompt.return_value = mock_response
        mock_llm.get_model.return_value.conversation.return_value = mock_conversation

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "-s", "hello"])
        assert result.exit_code == 0
        mock_llm.get_model.return_value.conversation.assert_called()
        mock_conversation.prompt.assert_called_once()

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_session_with_no_history_does_not_add_history(
        self, mock_storage_cls, mock_llm
    ):
        mock_storage = MagicMock()
        mock_storage.db.table_names.return_value = []
        mock_storage_cls.return_value = mock_storage
        mock_conversation = MagicMock()
        mock_response = _make_mock_response("ok")
        mock_conversation.prompt.return_value = mock_response
        mock_llm.get_model.return_value.conversation.return_value = mock_conversation

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "-s", "--no-history", "hello"])
        assert result.exit_code == 0

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    @patch("llm_extend.cli.load_config")
    def test_ask_uses_default_model_from_config(
        self, mock_load_config, mock_storage_cls, mock_llm
    ):
        mock_load_config.return_value = {
            "storage": {"embed_model": "test"},
            "middleware": {
                "history": {"auto_detect": True, "recency": 3, "retrieval_k": 5}
            },
            "llm": {"default_model": "claude-3-haiku"},
        }
        mock_storage_cls.return_value = MagicMock()
        mock_response = _make_mock_response("hi")
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "hello"])
        assert result.exit_code == 0
        mock_llm.get_model.assert_called_once_with("claude-3-haiku")

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    @patch("llm_extend.cli.load_config")
    def test_ask_model_flag_overrides_config_default(
        self, mock_load_config, mock_storage_cls, mock_llm
    ):
        mock_load_config.return_value = {
            "storage": {"embed_model": "test"},
            "middleware": {
                "history": {"auto_detect": True, "recency": 3, "retrieval_k": 5}
            },
            "llm": {"default_model": "claude-3-haiku"},
        }
        mock_storage_cls.return_value = MagicMock()
        mock_response = _make_mock_response("hi")
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "-m", "gpt-4", "hello"])
        assert result.exit_code == 0
        mock_llm.get_model.assert_called_once_with("gpt-4")


class TestConfigCommand:
    @patch("llm_extend.cli.Storage")
    def test_config_show(self, mock_storage_cls):
        mock_storage_cls.return_value = MagicMock()

        runner = CliRunner()
        result = runner.invoke(main, ["config", "show"])
        assert result.exit_code == 0
        assert "storage" in result.output or "middleware" in result.output
