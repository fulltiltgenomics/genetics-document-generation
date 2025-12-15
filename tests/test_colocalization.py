"""Tests for colocalization data processing."""

import polars as pl
import pytest

from src.config import Config
from src.processing.colocalization import ColocalizationProcessor


@pytest.fixture
def config(monkeypatch):
    """Create a minimal config for testing."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test_key")
    monkeypatch.setenv("GRAPI_BASE_URL", "https://api.example.com")
    return Config.from_env()


@pytest.fixture
def processor(config):
    """Create a colocalization processor for testing."""
    return ColocalizationProcessor(config)


class TestNormalizeCredibleSetsByVariant:
    """Tests for normalize_credible_sets_by_variant method."""

    def test_renames_beta_and_mlog10p(self, processor):
        """Test that beta and mlog10p columns are renamed."""
        cs_data = pl.DataFrame({
            "resource": ["finngen"],
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
            "beta": [0.5],
            "mlog10p": [10.0],
        })

        result = processor.normalize_credible_sets_by_variant(cs_data)

        assert "hit_beta" in result.columns
        assert "hit_mlog10p" in result.columns
        assert "beta" not in result.columns
        assert "mlog10p" not in result.columns
        assert result["hit_beta"][0] == 0.5
        assert result["hit_mlog10p"][0] == 10.0

    def test_adds_missing_columns_with_na(self, processor):
        """Test that missing columns are added with NA values."""
        cs_data = pl.DataFrame({
            "resource": ["finngen"],
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
            "beta": [0.5],
            "mlog10p": [10.0],
        })

        result = processor.normalize_credible_sets_by_variant(cs_data)

        assert "PP.H4.abf" in result.columns
        assert "cs_overlap" in result.columns
        assert result["PP.H4.abf"][0] == "NA"
        assert result["cs_overlap"][0] == "NA"

    def test_returns_none_for_empty_input(self, processor):
        """Test that None is returned for empty input."""
        assert processor.normalize_credible_sets_by_variant(None) is None
        assert processor.normalize_credible_sets_by_variant(pl.DataFrame()) is None

    def test_handles_missing_beta_or_mlog10p(self, processor):
        """Test that missing beta or mlog10p columns don't cause errors."""
        cs_data = pl.DataFrame({
            "resource": ["finngen"],
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
        })

        result = processor.normalize_credible_sets_by_variant(cs_data)

        assert result is not None
        assert "PP.H4.abf" in result.columns
        assert "cs_overlap" in result.columns


class TestMergeColocalizationData:
    """Tests for merge_colocalization_data method."""

    def test_merge_three_sources(self, processor):
        """Test merging data from all three sources."""
        coloc_by_cs = pl.DataFrame({
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
            "PP.H4.abf": [0.9],
        })

        coloc_by_variant = pl.DataFrame({
            "trait": ["GENE2"],
            "cell_type": ["liver"],
            "data_type": ["pQTL"],
            "PP.H4.abf": [0.85],
        })

        cs_by_variant = pl.DataFrame({
            "trait": ["GENE3"],
            "cell_type": ["brain"],
            "data_type": ["eQTL"],
            "PP.H4.abf": ["NA"],
        })

        result = processor.merge_colocalization_data(
            coloc_by_cs, coloc_by_variant, cs_by_variant
        )

        assert len(result) == 3
        assert set(result["trait"].to_list()) == {"GENE1", "GENE2", "GENE3"}

    def test_deduplicates_by_trait_cell_type(self, processor):
        """Test that duplicate trait-cell_type pairs are not added."""
        coloc_by_cs = pl.DataFrame({
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
            "PP.H4.abf": [0.9],
        })

        cs_by_variant = pl.DataFrame({
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
            "PP.H4.abf": ["NA"],
        })

        result = processor.merge_colocalization_data(
            coloc_by_cs, None, cs_by_variant
        )

        assert len(result) == 1
        assert result["PP.H4.abf"][0] == 0.9  # original value preserved

    def test_returns_none_for_all_none_inputs(self, processor):
        """Test that None is returned when all inputs are None."""
        result = processor.merge_colocalization_data(None, None, None)
        assert result is None

    def test_returns_single_source_unchanged(self, processor):
        """Test that single source is returned unchanged."""
        coloc_by_cs = pl.DataFrame({
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
            "PP.H4.abf": [0.9],
        })

        result = processor.merge_colocalization_data(coloc_by_cs, None, None)

        assert len(result) == 1
        assert result["trait"][0] == "GENE1"

    def test_handles_slightly_different_schemas(self, processor):
        """Test merging sources with some column differences."""
        coloc_by_cs = pl.DataFrame({
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "data_type": ["eQTL"],
            "PP.H4.abf": [0.9],
            "cs_overlap": ["overlap1"],
            "hit_beta": [0.5],
        })

        # cs_by_variant might have slightly different numeric types
        cs_by_variant = pl.DataFrame({
            "trait": ["GENE2"],
            "cell_type": ["liver"],
            "data_type": ["pQTL"],
            "PP.H4.abf": ["NA"],
            "cs_overlap": ["NA"],
            "hit_beta": [0.3],
        })

        result = processor.merge_colocalization_data(
            coloc_by_cs, None, cs_by_variant
        )

        assert len(result) == 2
        assert set(result["trait"].to_list()) == {"GENE1", "GENE2"}


class TestFilterByH4:
    """Tests for filter_by_h4 method."""

    def test_filters_by_h4_threshold(self, processor):
        """Test that rows below H4 threshold are filtered out."""
        coloc_df = pl.DataFrame({
            "trait": ["GENE1", "GENE2", "GENE3"],
            "cell_type": ["blood", "liver", "brain"],
            "PP.H4.abf": [0.9, 0.5, 0.85],
        })

        result = processor.filter_by_h4(coloc_df)

        # default threshold is 0.8
        assert len(result) == 2
        assert set(result["trait"].to_list()) == {"GENE1", "GENE3"}

    def test_returns_none_for_empty_after_filter(self, processor):
        """Test that None is returned when all rows are filtered out."""
        coloc_df = pl.DataFrame({
            "trait": ["GENE1"],
            "cell_type": ["blood"],
            "PP.H4.abf": [0.1],  # below threshold
        })

        result = processor.filter_by_h4(coloc_df)
        assert result is None

    def test_returns_none_for_none_input(self, processor):
        """Test that None is returned for None input."""
        assert processor.filter_by_h4(None) is None


class TestConfigColocSourceFlags:
    """Tests for colocalization source configuration flags."""

    def test_config_defaults(self, monkeypatch):
        """Test that colocalization source flags have correct defaults."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test_key")
        monkeypatch.setenv("GRAPI_BASE_URL", "https://api.example.com")

        config = Config.from_env()

        assert config.coloc_source_by_credible_set is True
        assert config.coloc_source_by_variant is True
        assert config.coloc_source_credible_sets_by_variant is False

    def test_config_custom_values(self, monkeypatch):
        """Test that custom colocalization source flags are read."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test_key")
        monkeypatch.setenv("GRAPI_BASE_URL", "https://api.example.com")
        monkeypatch.setenv("COLOC_SOURCE_BY_CREDIBLE_SET", "false")
        monkeypatch.setenv("COLOC_SOURCE_BY_VARIANT", "false")
        monkeypatch.setenv("COLOC_SOURCE_CREDIBLE_SETS_BY_VARIANT", "true")

        config = Config.from_env()

        assert config.coloc_source_by_credible_set is False
        assert config.coloc_source_by_variant is False
        assert config.coloc_source_credible_sets_by_variant is True
