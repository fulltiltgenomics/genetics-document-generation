"""Tests for configuration management."""

from unittest.mock import patch

import pytest

from src.config import Config


def test_config_from_env(tmp_path, monkeypatch):
    """Test loading configuration from environment variables."""
    # mock load_dotenv to prevent loading actual .env file
    with patch("src.config.load_dotenv"):
        # set required environment variables
        monkeypatch.setenv("LLM_API", "anthropic")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test_key")
        monkeypatch.setenv("GRAPI_BASE_URL", "https://api.example.com")
        # clear any values that might interfere with defaults
        monkeypatch.delenv("GRAPI_MAX_CONCURRENT", raising=False)
        monkeypatch.delenv("GENE_PROBABILITY_TOTAL", raising=False)

        config = Config.from_env()

        assert config.llm_api == "anthropic"
        assert config.anthropic_api_key == "test_key"
        assert config.grapi_base_url == "https://api.example.com"
        assert config.grapi_max_concurrent == 10  # default value
        assert config.gene_probability_total == 0.95  # default value


def test_config_missing_required_env(monkeypatch):
    """Test that missing required environment variables raise error."""
    # mock load_dotenv to prevent loading actual .env file
    with patch("src.config.load_dotenv"):
        # clear required environment variables
        monkeypatch.delenv("LLM_API", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("GRAPI_BASE_URL", raising=False)

        with pytest.raises(ValueError, match="Required environment variable"):
            Config.from_env()


def test_config_ensure_directories(tmp_path, monkeypatch):
    """Test that ensure_directories creates necessary directories."""
    with patch("src.config.load_dotenv"):
        monkeypatch.setenv("LLM_API", "anthropic")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test_key")
        monkeypatch.setenv("GRAPI_BASE_URL", "https://api.example.com")
        monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
        monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))

        config = Config.from_env()
        config.ensure_directories()

        assert config.output_dir.exists()
        assert config.cache_dir.exists()
        assert config.log_dir.exists()
