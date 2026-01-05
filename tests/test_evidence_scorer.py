"""Tests for evidence scorer."""

from unittest.mock import MagicMock

import polars as pl
import pytest

from src.models.evidence import EvidenceType, GeneTier
from src.models.gene import Gene
from src.processing.evidence_scorer import (
    CODING_CONSEQUENCES,
    LOF_CONSEQUENCES,
    MISSENSE_CONSEQUENCES,
    OTHER_CODING_CONSEQUENCES,
    EvidenceScorer,
    V2GScorer,
)


@pytest.fixture
def mock_config():
    """Create mock config for testing."""
    config = MagicMock()
    config.min_pip_coding = 0.05
    # V2G config
    config.v2g_prior_mode = "uniform"
    config.v2g_evidence_mode = "binary"
    config.v2g_distance_decay_rate = 5e-6
    config.v2g_enrichment_coding_lof = 35.0
    config.v2g_enrichment_coding_missense = 12.0
    config.v2g_enrichment_eqtl = 8.0
    config.v2g_enrichment_sqtl = 6.0
    config.v2g_enrichment_caqtl = 4.0
    config.v2g_enrichment_pqtl = 15.0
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
        df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE1"],
                "most_severe": ["missense_variant"],
                "pip": [0.1],
            }
        )
        assert scorer._has_coding_variant("GENE1", df) is True

    def test_returns_false_for_coding_variant_below_threshold(self, scorer):
        """Test returns False for coding variant with PIP <= threshold."""
        df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE1"],
                "most_severe": ["missense_variant"],
                "pip": [0.01],
            }
        )
        assert scorer._has_coding_variant("GENE1", df) is False

    def test_returns_false_for_non_coding_variant(self, scorer):
        """Test returns False for non-coding variant."""
        df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE1"],
                "most_severe": ["intron_variant"],
                "pip": [0.5],
            }
        )
        assert scorer._has_coding_variant("GENE1", df) is False

    def test_returns_false_for_different_gene(self, scorer):
        """Test returns False when variant is in different gene."""
        df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE2"],
                "most_severe": ["missense_variant"],
                "pip": [0.5],
            }
        )
        assert scorer._has_coding_variant("GENE1", df) is False


class TestAssignTier:
    """Tests for _assign_tier method."""

    def test_external_tier_overrides(self, scorer):
        """Test that external tier assignment overrides automatic."""
        df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE1"],
                "most_severe": ["missense_variant"],
                "pip": [0.5],
            }
        )
        tier = scorer._assign_tier("GENE1", df, None, None, external_tier=3)
        assert tier == GeneTier.TIER3

    def test_tier1_for_coding_variant(self, scorer):
        """Test tier 1 assignment for coding variant."""
        df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE1"],
                "most_severe": ["missense_variant"],
                "pip": [0.5],
            }
        )
        tier = scorer._assign_tier("GENE1", df, None, None)
        assert tier == GeneTier.TIER1

    def test_tier2_for_eqtl_evidence(self, scorer):
        """Test tier 2 assignment for eQTL evidence."""
        variants_df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE2"],
                "most_severe": ["intron_variant"],
                "pip": [0.5],
            }
        )
        coloc_df = pl.DataFrame(
            {
                "trait": ["GENE1"],
                "data_type": ["eQTL"],
            }
        )
        tier = scorer._assign_tier("GENE1", variants_df, coloc_df, None)
        assert tier == GeneTier.TIER2

    def test_tier3_for_no_evidence(self, scorer):
        """Test tier 3 assignment when no evidence."""
        variants_df = pl.DataFrame(
            {
                "gene_most_severe": ["GENE2"],
                "most_severe": ["intron_variant"],
                "pip": [0.5],
            }
        )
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


class TestCodingConsequenceClassification:
    """Tests for coding consequence classification into LoF and missense."""

    def test_lof_consequences(self):
        """Test LoF consequences are correctly classified."""
        expected_lof = [
            "frameshift_variant",
            "stop_gained",
            "stop_lost",
            "start_lost",
            "splice_acceptor_variant",
            "splice_donor_variant",
            "transcript_ablation",
        ]
        for consequence in expected_lof:
            assert consequence in LOF_CONSEQUENCES

    def test_missense_consequences(self):
        """Test missense consequences are correctly classified."""
        expected_missense = ["missense_variant", "protein_altering_variant"]
        for consequence in expected_missense:
            assert consequence in MISSENSE_CONSEQUENCES

    def test_other_coding_consequences(self):
        """Test other coding consequences are correctly classified."""
        expected_other = [
            "inframe_insertion",
            "inframe_deletion",
            "incomplete_terminal_codon_variant",
            "coding_sequence_variant",
        ]
        for consequence in expected_other:
            assert consequence in OTHER_CODING_CONSEQUENCES

    def test_combined_equals_coding_consequences(self):
        """Test that combined sets equal CODING_CONSEQUENCES."""
        combined = LOF_CONSEQUENCES | MISSENSE_CONSEQUENCES | OTHER_CODING_CONSEQUENCES
        assert combined == CODING_CONSEQUENCES


@pytest.fixture
def v2g_config():
    """Create mock config for V2G testing."""
    config = MagicMock()
    config.v2g_enabled = True
    config.v2g_prior_mode = "uniform"
    config.v2g_evidence_mode = "binary"
    config.v2g_distance_decay_rate = 5e-6
    config.v2g_enrichment_coding_lof = 35.0
    config.v2g_enrichment_coding_missense = 12.0
    config.v2g_enrichment_eqtl = 8.0
    config.v2g_enrichment_sqtl = 6.0
    config.v2g_enrichment_caqtl = 4.0
    config.v2g_enrichment_pqtl = 15.0
    return config


class TestV2GUniformPrior:
    """Tests for V2G uniform prior calculation."""

    def test_uniform_prior_single_gene(self, v2g_config):
        """Test uniform prior for single gene."""
        scorer = V2GScorer(v2g_config)
        gene = Gene("ENSG1", "GENE1", "1", 1000, 2000, "+")
        prior = scorer._compute_gene_prior(gene, 1500, [gene])
        assert prior == pytest.approx(1.0)

    def test_uniform_prior_multiple_genes(self, v2g_config):
        """Test uniform prior distributes equally across genes."""
        scorer = V2GScorer(v2g_config)
        genes = [
            Gene("ENSG1", "GENE1", "1", 1000, 2000, "+"),
            Gene("ENSG2", "GENE2", "1", 3000, 4000, "+"),
            Gene("ENSG3", "GENE3", "1", 5000, 6000, "+"),
            Gene("ENSG4", "GENE4", "1", 7000, 8000, "+"),
        ]
        prior = scorer._compute_gene_prior(genes[0], 1500, genes)
        assert prior == pytest.approx(0.25)


class TestV2GDistancePrior:
    """Tests for V2G distance-based prior calculation."""

    def test_distance_prior_overlapping_variant(self, v2g_config):
        """Test distance prior when variant overlaps gene."""
        v2g_config.v2g_prior_mode = "distance"
        scorer = V2GScorer(v2g_config)
        genes = [
            Gene("ENSG1", "GENE1", "1", 1000, 2000, "+"),
            Gene("ENSG2", "GENE2", "1", 100000, 101000, "+"),
        ]
        # variant at 1500 is inside GENE1 (distance 0)
        prior_gene1 = scorer._compute_gene_prior(genes[0], 1500, genes)
        prior_gene2 = scorer._compute_gene_prior(genes[1], 1500, genes)
        # gene1 should have higher prior (closer)
        assert prior_gene1 > prior_gene2

    def test_distance_prior_sums_to_one(self, v2g_config):
        """Test that distance-based priors sum to 1."""
        v2g_config.v2g_prior_mode = "distance"
        scorer = V2GScorer(v2g_config)
        genes = [
            Gene("ENSG1", "GENE1", "1", 1000, 2000, "+"),
            Gene("ENSG2", "GENE2", "1", 5000, 6000, "+"),
        ]
        total = sum(scorer._compute_gene_prior(g, 3000, genes) for g in genes)
        assert total == pytest.approx(1.0)


class TestV2GEvidenceStrength:
    """Tests for V2G evidence strength detection."""

    def test_lof_evidence_binary(self, v2g_config):
        """Test LoF evidence detection in binary mode."""
        scorer = V2GScorer(v2g_config)
        variant_row = {
            "chr": "1",
            "pos": 1500,
            "ref": "A",
            "alt": "T",
            "pip": 0.8,
            "gene_most_severe": "GENE1",
            "most_severe": "stop_gained",
        }
        e_ijk = scorer._get_evidence_strength(
            variant_row, "GENE1", EvidenceType.CODING_LOF, None, None
        )
        assert e_ijk == 1.0

    def test_lof_evidence_different_gene(self, v2g_config):
        """Test LoF evidence returns 0 for different gene."""
        scorer = V2GScorer(v2g_config)
        variant_row = {
            "gene_most_severe": "GENE1",
            "most_severe": "stop_gained",
            "pip": 0.8,
        }
        e_ijk = scorer._get_evidence_strength(
            variant_row, "GENE2", EvidenceType.CODING_LOF, None, None
        )
        assert e_ijk == 0.0

    def test_missense_evidence_binary(self, v2g_config):
        """Test missense evidence detection in binary mode."""
        scorer = V2GScorer(v2g_config)
        variant_row = {
            "gene_most_severe": "GENE1",
            "most_severe": "missense_variant",
            "pip": 0.5,
        }
        e_ijk = scorer._get_evidence_strength(
            variant_row, "GENE1", EvidenceType.CODING_MISSENSE, None, None
        )
        assert e_ijk == 1.0

    def test_lof_evidence_continuous(self, v2g_config):
        """Test LoF evidence returns PIP in continuous mode."""
        v2g_config.v2g_evidence_mode = "continuous"
        scorer = V2GScorer(v2g_config)
        variant_row = {
            "gene_most_severe": "GENE1",
            "most_severe": "frameshift_variant",
            "pip": 0.75,
        }
        e_ijk = scorer._get_evidence_strength(
            variant_row, "GENE1", EvidenceType.CODING_LOF, None, None
        )
        assert e_ijk == pytest.approx(0.75)

    def test_eqtl_evidence_binary(self, v2g_config):
        """Test eQTL evidence detection in binary mode."""
        scorer = V2GScorer(v2g_config)
        coloc_df = pl.DataFrame(
            {
                "trait": ["GENE1", "GENE2"],
                "data_type": ["eQTL", "eQTL"],
                "PP.H4.abf": [0.9, 0.85],
            }
        )
        e_ijk = scorer._get_evidence_strength({}, "GENE1", EvidenceType.EQTL, coloc_df, None)
        assert e_ijk == 1.0

    def test_eqtl_evidence_continuous(self, v2g_config):
        """Test eQTL evidence returns H4 in continuous mode."""
        v2g_config.v2g_evidence_mode = "continuous"
        scorer = V2GScorer(v2g_config)
        coloc_df = pl.DataFrame(
            {
                "trait": ["GENE1"],
                "data_type": ["eQTL"],
                "PP.H4.abf": [0.92],
            }
        )
        e_ijk = scorer._get_evidence_strength({}, "GENE1", EvidenceType.EQTL, coloc_df, None)
        assert e_ijk == pytest.approx(0.92)

    def test_no_evidence_returns_zero(self, v2g_config):
        """Test returns 0 when no evidence exists."""
        scorer = V2GScorer(v2g_config)
        e_ijk = scorer._get_evidence_strength({}, "GENE1", EvidenceType.EQTL, None, None)
        assert e_ijk == 0.0


class TestV2GWeightCalculation:
    """Tests for V2G weight calculation."""

    def test_weight_with_lof_evidence(self, v2g_config):
        """Test weight calculation with LoF evidence."""
        scorer = V2GScorer(v2g_config)
        gene = Gene("ENSG1", "GENE1", "1", 1000, 2000, "+")
        genes = [gene]
        variant_row = {
            "chr": "1",
            "pos": 1500,
            "ref": "A",
            "alt": "T",
            "pip": 0.8,
            "gene_most_severe": "GENE1",
            "most_severe": "stop_gained",
        }
        weight = scorer._compute_variant_gene_weight(variant_row, gene, genes, None, None)
        # prior = 1.0 (single gene, uniform)
        # LoF enrichment factor: 1 + (35 - 1) * 1 = 35
        assert weight == pytest.approx(1.0 * 35)

    def test_weight_no_evidence(self, v2g_config):
        """Test weight equals prior when no evidence."""
        scorer = V2GScorer(v2g_config)
        genes = [
            Gene("ENSG1", "GENE1", "1", 1000, 2000, "+"),
            Gene("ENSG2", "GENE2", "1", 3000, 4000, "+"),
        ]
        variant_row = {
            "chr": "1",
            "pos": 2500,
            "pip": 0.5,
            "gene_most_severe": "OTHER",
            "most_severe": "intron_variant",
        }
        weight = scorer._compute_variant_gene_weight(variant_row, genes[0], genes, None, None)
        # prior = 0.5 (2 genes, uniform), no evidence multiplier
        assert weight == pytest.approx(0.5)


class TestV2GPosteriorCalculation:
    """Tests for V2G posterior probability calculation."""

    def test_posterior_single_variant_single_gene(self, v2g_config):
        """Test posterior with single variant and gene."""
        scorer = V2GScorer(v2g_config)
        genes = [Gene("ENSG1", "GENE1", "1", 1000, 2000, "+")]
        variants_df = pl.DataFrame(
            {
                "chr": ["1"],
                "pos": [1500],
                "ref": ["A"],
                "alt": ["T"],
                "pip": [1.0],
                "gene_most_severe": ["GENE1"],
                "most_severe": ["stop_gained"],
            }
        )
        posteriors = scorer.compute_gene_posteriors(genes, variants_df, None, None)
        # single gene gets all probability, scaled to 0.95
        assert posteriors["GENE1"] == pytest.approx(0.95)

    def test_posterior_with_evidence_routing(self, v2g_config):
        """Test posterior routes probability to gene with evidence."""
        scorer = V2GScorer(v2g_config)
        genes = [
            Gene("ENSG1", "GENE1", "1", 1000, 2000, "+"),
            Gene("ENSG2", "GENE2", "1", 3000, 4000, "+"),
        ]
        variants_df = pl.DataFrame(
            {
                "chr": ["1"],
                "pos": [1500],
                "ref": ["A"],
                "alt": ["T"],
                "pip": [1.0],
                "gene_most_severe": ["GENE1"],
                "most_severe": ["stop_gained"],
            }
        )
        posteriors = scorer.compute_gene_posteriors(genes, variants_df, None, None)
        # GENE1 has LoF evidence, should get much higher posterior
        assert posteriors["GENE1"] > posteriors["GENE2"]
        # posteriors should sum to 0.95 (assuming 95% prob causal gene is among considered genes)
        assert posteriors["GENE1"] + posteriors["GENE2"] == pytest.approx(0.95)

    def test_posterior_multiple_variants(self, v2g_config):
        """Test posterior marginalizes over multiple variants."""
        scorer = V2GScorer(v2g_config)
        genes = [
            Gene("ENSG1", "GENE1", "1", 1000, 2000, "+"),
            Gene("ENSG2", "GENE2", "1", 3000, 4000, "+"),
        ]
        variants_df = pl.DataFrame(
            {
                "chr": ["1", "1"],
                "pos": [1500, 3500],
                "ref": ["A", "G"],
                "alt": ["T", "C"],
                "pip": [0.6, 0.4],
                "gene_most_severe": ["GENE1", "GENE2"],
                "most_severe": ["stop_gained", "missense_variant"],
            }
        )
        posteriors = scorer.compute_gene_posteriors(genes, variants_df, None, None)
        # both genes have evidence, posteriors scaled to sum to 0.95
        assert posteriors["GENE1"] + posteriors["GENE2"] == pytest.approx(0.95)

    def test_posterior_empty_returns_empty(self, v2g_config):
        """Test empty inputs return empty dict."""
        scorer = V2GScorer(v2g_config)
        posteriors = scorer.compute_gene_posteriors([], None, None, None)
        assert posteriors == {}


class TestV2GIntegration:
    """Integration tests for V2G scoring with EvidenceScorer."""

    def test_score_association_includes_v2g(self, mock_config):
        """Test that score_association_genes includes V2G score."""
        scorer = EvidenceScorer(mock_config)
        genes = [Gene("ENSG1", "GENE1", "1", 1000, 2000, "+")]
        variants_df = pl.DataFrame(
            {
                "chr": ["1"],
                "pos": [1500],
                "ref": ["A"],
                "alt": ["T"],
                "pip": [0.8],
                "gene_most_severe": ["GENE1"],
                "most_severe": ["missense_variant"],
            }
        )

        scores = scorer.score_association_genes("test_assoc", genes, 1500, variants_df, None, None)

        evidence = scores.gene_evidence["GENE1"]
        assert evidence.tier == GeneTier.TIER1
        assert evidence.score > 0
