from unittest.mock import patch, MagicMock
from click.testing import CliRunner
from llm_extend.cli import main


class TestAskCommand:
    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_calls_llm(self, mock_storage_cls, mock_llm):
        mock_storage_cls.return_value = MagicMock()
        mock_response = MagicMock()
        mock_response.text.return_value = "hello back"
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
        mock_response = MagicMock()
        mock_response.text.return_value = "response"
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "-m", "gpt-4", "hello"])
        assert result.exit_code == 0
        mock_llm.get_model.assert_called_once_with("gpt-4")

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_outputs_response_text(self, mock_storage_cls, mock_llm):
        mock_storage_cls.return_value = MagicMock()
        mock_response = MagicMock()
        mock_response.text.return_value = "the answer is 42"
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "what is the answer"])
        assert result.exit_code == 0
        assert "the answer is 42" in result.output

    @patch("llm_extend.cli.llm")
    @patch("llm_extend.cli.Storage")
    def test_ask_default_model(self, mock_storage_cls, mock_llm):
        mock_storage_cls.return_value = MagicMock()
        mock_response = MagicMock()
        mock_response.text.return_value = ""
        mock_llm.get_model.return_value.prompt.return_value = mock_response

        runner = CliRunner()
        result = runner.invoke(main, ["ask", "hello"])
        assert result.exit_code == 0
        mock_llm.get_model.assert_called_once_with(None)


class TestConfigCommand:
    @patch("llm_extend.cli.Storage")
    def test_config_show(self, mock_storage_cls):
        mock_storage_cls.return_value = MagicMock()

        runner = CliRunner()
        result = runner.invoke(main, ["config", "show"])
        assert result.exit_code == 0
        assert "storage" in result.output or "middleware" in result.output
