"""Tests for evidence scorer."""

from unittest.mock import MagicMock

import polars as pl
import pytest

from src.models.evidence import GeneTier
from src.models.gene import Gene
from src.processing.evidence_scorer import CODING_CONSEQUENCES, EvidenceScorer


@pytest.fixture
def mock_config():
    """Create mock config for testing."""
    config = MagicMock()
    config.gene_probability_total = 0.95
    config.gene_tier1_weight = 10.0
    config.gene_tier2_weight = 4.0
    config.min_pip_coding = 0.05
    return config


@pytest.fixture
def scorer(mock_config):
    """Create evidence scorer with mock config."""
    return EvidenceScorer(mock_config)


@pytest.fixture
def sample_gene():
    """Create a sample gene for testing."""
    return Gene(
        gene_id="ENSG00000000001",
        gene_symbol="GENE1",
        chr="1",
        start=1000,
        end=2000,
        strand="+",
    )


class TestHasCodingVariant:
    """Tests for _has_coding_variant method."""

    def test_returns_false_for_none_df(self, scorer):
        """Test returns False when variants_df is None."""
        assert scorer._has_coding_variant("GENE1", None) is False

    def test_returns_false_for_empty_df(self, scorer):
        """Test returns False when variants_df is empty."""
        df = pl.DataFrame()
        assert scorer._has_coding_variant("GENE1", df) is False

    def test_returns_false_when_missing_columns(self, scorer):
        """Test returns False when required columns are missing."""
        df = pl.DataFrame({"other_col": ["val"]})
        assert scorer._has_coding_variant("GENE1", df) is False

    def test_returns_true_for_coding_variant_above_threshold(self, scorer):
        """Test returns True for coding variant with PIP > threshold."""
        df = pl.DataFrame({
            "gene_most_severe": ["GENE1"],
            "most_severe": ["missense_variant"],
            "pip": [0.1],
        })
        assert scorer._has_coding_variant("GENE1", df) is True

    def test_returns_false_for_coding_variant_below_threshold(self, scorer):
        """Test returns False for coding variant with PIP <= threshold."""
        df = pl.DataFrame({
            "gene_most_severe": ["GENE1"],
            "most_severe": ["missense_variant"],
            "pip": [0.01],
        })
        assert scorer._has_coding_variant("GENE1", df) is False

    def test_returns_false_for_non_coding_variant(self, scorer):
        """Test returns False for non-coding variant."""
        df = pl.DataFrame({
            "gene_most_severe": ["GENE1"],
            "most_severe": ["intron_variant"],
            "pip": [0.5],
        })
        assert scorer._has_coding_variant("GENE1", df) is False

    def test_returns_false_for_different_gene(self, scorer):
        """Test returns False when variant is in different gene."""
        df = pl.DataFrame({
            "gene_most_severe": ["GENE2"],
            "most_severe": ["missense_variant"],
            "pip": [0.5],
        })
        assert scorer._has_coding_variant("GENE1", df) is False


class TestCalculateProbabilities:
    """Tests for _calculate_probabilities method."""

    def test_empty_genes_list(self, scorer):
        """Test returns empty dict for empty gene list."""
        result = scorer._calculate_probabilities([], {})
        assert result == {}

    def test_single_tier3_gene(self, scorer):
        """Test probability for single tier 3 gene."""
        genes = ["GENE1"]
        tiers = {"GENE1": GeneTier.TIER3}
        result = scorer._calculate_probabilities(genes, tiers)
        assert result["GENE1"] == pytest.approx(0.95)

    def test_single_tier1_gene(self, scorer):
        """Test probability for single tier 1 gene."""
        genes = ["GENE1"]
        tiers = {"GENE1": GeneTier.TIER1}
        result = scorer._calculate_probabilities(genes, tiers)
        # denom = 1 + (1 * (10 - 1)) = 10
        # prob = 10 * 0.95 / 10 = 0.95
        assert result["GENE1"] == pytest.approx(0.95)

    def test_two_tier3_genes(self, scorer):
        """Test probabilities for two tier 3 genes."""
        genes = ["GENE1", "GENE2"]
        tiers = {"GENE1": GeneTier.TIER3, "GENE2": GeneTier.TIER3}
        result = scorer._calculate_probabilities(genes, tiers)
        # denom = 2
        # prob = 0.95 / 2 = 0.475
        assert result["GENE1"] == pytest.approx(0.475)
        assert result["GENE2"] == pytest.approx(0.475)

    def test_one_tier1_one_tier3(self, scorer):
        """Test probabilities for mix of tier 1 and tier 3."""
        genes = ["GENE1", "GENE2"]
        tiers = {"GENE1": GeneTier.TIER1, "GENE2": GeneTier.TIER3}
        result = scorer._calculate_probabilities(genes, tiers)
        # denom = 2 + (1 * 9) = 11
        # tier1 prob = 10 * 0.95 / 11 = 0.8636
        # tier3 prob = 0.95 / 11 = 0.0864
        assert result["GENE1"] == pytest.approx(10 * 0.95 / 11)
        assert result["GENE2"] == pytest.approx(0.95 / 11)

    def test_one_tier2_one_tier3(self, scorer):
        """Test probabilities for mix of tier 2 and tier 3."""
        genes = ["GENE1", "GENE2"]
        tiers = {"GENE1": GeneTier.TIER2, "GENE2": GeneTier.TIER3}
        result = scorer._calculate_probabilities(genes, tiers)
        # denom = 2 + (1 * 3) = 5
        # tier2 prob = 4 * 0.95 / 5 = 0.76
        # tier3 prob = 0.95 / 5 = 0.19
        assert result["GENE1"] == pytest.approx(4 * 0.95 / 5)
        assert result["GENE2"] == pytest.approx(0.95 / 5)


class TestAssignTier:
    """Tests for _assign_tier method."""

    def test_external_tier_overrides(self, scorer):
        """Test that external tier assignment overrides automatic."""
        df = pl.DataFrame({
            "gene_most_severe": ["GENE1"],
            "most_severe": ["missense_variant"],
            "pip": [0.5],
        })
        tier = scorer._assign_tier("GENE1", df, None, None, external_tier=3)
        assert tier == GeneTier.TIER3

    def test_tier1_for_coding_variant(self, scorer):
        """Test tier 1 assignment for coding variant."""
        df = pl.DataFrame({
            "gene_most_severe": ["GENE1"],
            "most_severe": ["missense_variant"],
            "pip": [0.5],
        })
        tier = scorer._assign_tier("GENE1", df, None, None)
        assert tier == GeneTier.TIER1

    def test_tier2_for_eqtl_evidence(self, scorer):
        """Test tier 2 assignment for eQTL evidence."""
        variants_df = pl.DataFrame({
            "gene_most_severe": ["GENE2"],
            "most_severe": ["intron_variant"],
            "pip": [0.5],
        })
        coloc_df = pl.DataFrame({
            "trait": ["GENE1"],
            "data_type": ["eQTL"],
        })
        tier = scorer._assign_tier("GENE1", variants_df, coloc_df, None)
        assert tier == GeneTier.TIER2

    def test_tier3_for_no_evidence(self, scorer):
        """Test tier 3 assignment when no evidence."""
        variants_df = pl.DataFrame({
            "gene_most_severe": ["GENE2"],
            "most_severe": ["intron_variant"],
            "pip": [0.5],
        })
        tier = scorer._assign_tier("GENE1", variants_df, None, None)
        assert tier == GeneTier.TIER3


class TestCodingConsequences:
    """Tests for CODING_CONSEQUENCES constant."""

    def test_contains_expected_consequences(self):
        """Test that expected coding consequences are present."""
        expected = [
            "missense_variant",
            "frameshift_variant",
            "stop_gained",
            "stop_lost",
            "start_lost",
            "splice_acceptor_variant",
            "splice_donor_variant",
        ]
        for consequence in expected:
            assert consequence in CODING_CONSEQUENCES

    def test_excludes_non_coding(self):
        """Test that non-coding consequences are not included."""
        non_coding = [
            "intron_variant",
            "synonymous_variant",
            "3_prime_UTR_variant",
            "5_prime_UTR_variant",
            "intergenic_variant",
        ]
        for consequence in non_coding:
            assert consequence not in CODING_CONSEQUENCES
