"""Gene tier assignment and probability scoring."""

import polars as pl

from ..config import Config
from ..models.evidence import AssociationGeneScores, GeneEvidence, GeneTier
from ..models.gene import Gene
from ..utils.logging import get_logger

logger = get_logger()


# coding variant consequences for tier 1
CODING_CONSEQUENCES = {
    "missense_variant",
    "frameshift_variant",
    "inframe_insertion",
    "inframe_deletion",
    "transcript_ablation",
    "stop_gained",
    "stop_lost",
    "start_lost",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "incomplete_terminal_codon_variant",
    "protein_altering_variant",
    "coding_sequence_variant",
}


class EvidenceScorer:
    """Assigns tiers and calculates culprit probabilities for genes."""

    def __init__(self, config: Config):
        """Initialize evidence scorer.

        Args:
            config: Application configuration
        """
        self._config = config

    def _has_coding_variant(
        self, gene_symbol: str, variants_df: pl.DataFrame
    ) -> bool:
        """Check if gene has a coding variant above PIP threshold.

        Args:
            gene_symbol: Gene symbol
            variants_df: DataFrame with variant data

        Returns:
            True if gene has coding variant above threshold
        """
        if variants_df is None or len(variants_df) == 0:
            return False

        if "gene_most_severe" not in variants_df.columns:
            return False

        # filter to variants in this gene
        gene_variants = variants_df.filter(pl.col("gene_most_severe") == gene_symbol)

        if len(gene_variants) == 0:
            return False

        # check for coding consequences with PIP > threshold
        coding_variants = gene_variants.filter(
            (pl.col("most_severe").is_in(CODING_CONSEQUENCES))
            & (pl.col("pip") > self._config.min_pip_coding)
        )

        return len(coding_variants) > 0

    def _has_qtl_evidence(
        self,
        gene_symbol: str,
        colocalization_df: pl.DataFrame | None,
    ) -> tuple[bool, bool, bool, bool]:
        """Check if gene has QTL evidence.

        Args:
            gene_symbol: Gene symbol
            colocalization_df: DataFrame with colocalization data

        Returns:
            Tuple of (has_eqtl, has_pqtl, has_sqtl, has_caqtl)
        """
        if colocalization_df is None or len(colocalization_df) == 0:
            return False, False, False, False

        if "trait" not in colocalization_df.columns or "data_type" not in colocalization_df.columns:
            return False, False, False, False

        # filter to this gene
        gene_coloc = colocalization_df.filter(pl.col("trait") == gene_symbol)

        if len(gene_coloc) == 0:
            return False, False, False, False

        # check each QTL type
        has_eqtl = len(gene_coloc.filter(pl.col("data_type") == "eQTL")) > 0
        has_pqtl = len(gene_coloc.filter(pl.col("data_type") == "pQTL")) > 0
        has_sqtl = len(gene_coloc.filter(pl.col("data_type") == "sQTL")) > 0
        has_caqtl = len(gene_coloc.filter(pl.col("data_type") == "caQTL")) > 0

        return has_eqtl, has_pqtl, has_sqtl, has_caqtl

    def _has_caqtl_via_peak_to_gene(
        self,
        gene_symbol: str,
        colocalization_df: pl.DataFrame | None,
        peak_to_gene_df: pl.DataFrame | None,
    ) -> bool:
        """Check if gene has caQTL evidence via peak-to-gene links.

        Args:
            gene_symbol: Gene symbol
            colocalization_df: DataFrame with colocalization data
            peak_to_gene_df: DataFrame with peak-to-gene links

        Returns:
            True if gene has caQTL evidence
        """
        if peak_to_gene_df is None or colocalization_df is None:
            return False
        if len(peak_to_gene_df) == 0 or len(colocalization_df) == 0:
            return False

        gene_peaks = peak_to_gene_df.filter(pl.col("symbol") == gene_symbol)
        if len(gene_peaks) == 0:
            return False

        for peak_row in gene_peaks.iter_rows(named=True):
            peak_id = peak_row["peak_id"]
            cell_type = peak_row["cell_type"]
            matching_coloc = colocalization_df.filter(
                (pl.col("trait") == peak_id)
                & (pl.col("cell_type") == cell_type)
                & (pl.col("data_type") == "caQTL")
            )
            if len(matching_coloc) > 0:
                return True

        return False

    def _assign_tier(
        self,
        gene_symbol: str,
        variants_df: pl.DataFrame,
        colocalization_df: pl.DataFrame | None,
        peak_to_gene_df: pl.DataFrame | None,
        external_tier: int | None = None,
    ) -> GeneTier:
        """Assign tier to a gene.

        Args:
            gene_symbol: Gene symbol
            variants_df: DataFrame with variant data
            colocalization_df: DataFrame with colocalization data
            peak_to_gene_df: DataFrame with peak-to-gene links for caQTL evidence
            external_tier: External tier assignment from credible set file (overrides automatic)

        Returns:
            Assigned tier
        """
        # external tier overrides automatic assignment
        if external_tier is not None:
            return GeneTier(external_tier)

        # tier 1: has coding variant
        if self._has_coding_variant(gene_symbol, variants_df):
            return GeneTier.TIER1

        # tier 2: has QTL evidence (eQTL, pQTL, sQTL from colocalization,
        # or caQTL via peak-to-gene links)
        has_eqtl, has_pqtl, has_sqtl, _ = self._has_qtl_evidence(
            gene_symbol, colocalization_df
        )
        has_caqtl = self._has_caqtl_via_peak_to_gene(
            gene_symbol, colocalization_df, peak_to_gene_df
        )
        if has_eqtl or has_pqtl or has_sqtl or has_caqtl:
            return GeneTier.TIER2

        # tier 3: no specific evidence
        return GeneTier.TIER3

    def _calculate_probabilities(
        self,
        genes: list[str],
        tiers: dict[str, GeneTier],
    ) -> dict[str, float]:
        """Calculate culprit probabilities for genes based on tiers.

        Args:
            genes: List of gene symbols
            tiers: Dict mapping gene symbols to tiers

        Returns:
            Dict mapping gene symbols to probabilities
        """
        n = len(genes)
        if n == 0:
            return {}

        p = self._config.gene_probability_total
        c1 = self._config.gene_tier1_weight
        c2 = self._config.gene_tier2_weight

        # count genes in each tier
        tier1_genes = [g for g in genes if tiers[g] == GeneTier.TIER1]
        tier2_genes = [g for g in genes if tiers[g] == GeneTier.TIER2]
        n1 = len(tier1_genes)
        n2 = len(tier2_genes)

        # calculate denominator: N + (n1 * (C1 - 1)) + (n2 * (C2 - 1))
        denom = n + (n1 * (c1 - 1)) + (n2 * (c2 - 1))

        # assign probabilities
        probabilities = {}
        for gene in genes:
            tier = tiers[gene]
            if tier == GeneTier.TIER1:
                probabilities[gene] = c1 * p / denom
            elif tier == GeneTier.TIER2:
                probabilities[gene] = c2 * p / denom
            else:
                probabilities[gene] = p / denom

        return probabilities

    def score_association_genes(
        self,
        association_id: str,
        genes: list[Gene],
        lead_variant_pos: int,
        variants_df: pl.DataFrame,
        colocalization_df: pl.DataFrame | None,
        peak_to_gene_df: pl.DataFrame | None,
        external_tiers: dict[str, int] | None = None,
    ) -> AssociationGeneScores:
        """Score all genes in an association.

        Args:
            association_id: Association/credible set ID
            genes: List of genes in the association
            lead_variant_pos: Position of lead variant
            variants_df: DataFrame with variant data
            colocalization_df: DataFrame with colocalization data
            peak_to_gene_df: DataFrame with peak-to-gene links (filtered by cell type)
            external_tiers: External tier assignments from credible set file

        Returns:
            Association gene scores with all evidence
        """
        external_tiers = external_tiers or {}
        scores = AssociationGeneScores(
            association_id=association_id,
            total_probability=self._config.gene_probability_total,
        )

        # handle empty gene list
        if not genes:
            logger.debug(f"No genes found for {association_id}, returning empty scores")
            return scores

        # assign tiers to all genes
        tiers = {}
        for gene in genes:
            external_tier = external_tiers.get(gene.gene_symbol)
            tier = self._assign_tier(
                gene.gene_symbol, variants_df, colocalization_df, peak_to_gene_df, external_tier
            )
            tiers[gene.gene_symbol] = tier

        # calculate probabilities
        gene_symbols = [g.gene_symbol for g in genes]
        probabilities = self._calculate_probabilities(gene_symbols, tiers)

        # find nearest gene(s)
        min_distance = min(g.distance_to_position(lead_variant_pos) for g in genes)
        nearest_genes = {
            g.gene_symbol for g in genes if g.distance_to_position(lead_variant_pos) == min_distance
        }

        # create evidence for each gene
        for gene in genes:
            has_coding = self._has_coding_variant(gene.gene_symbol, variants_df)
            has_eqtl, has_pqtl, has_sqtl, has_caqtl = self._has_qtl_evidence(
                gene.gene_symbol, colocalization_df
            )

            # check resource-specific evidence
            finngen_eqtl = False
            finngen_caqtl = False
            finngen_pqtl = False
            ukbb_pqtl = False
            other_eqtl = False
            other_sqtl = False
            other_pqtl = False

            if colocalization_df is not None and len(colocalization_df) > 0:
                gene_coloc = colocalization_df.filter(pl.col("trait") == gene.gene_symbol)
                if len(gene_coloc) > 0 and "resource" in gene_coloc.columns:
                    finngen_eqtl = len(
                        gene_coloc.filter(
                            (pl.col("resource") == "finngen") & (pl.col("data_type") == "eQTL")
                        )
                    ) > 0
                    finngen_pqtl = len(
                        gene_coloc.filter(
                            (pl.col("resource") == "finngen") & (pl.col("data_type") == "pQTL")
                        )
                    ) > 0
                    ukbb_pqtl = len(
                        gene_coloc.filter(
                            (pl.col("resource") == "ukbb") & (pl.col("data_type") == "pQTL")
                        )
                    ) > 0
                    other_eqtl = len(
                        gene_coloc.filter(
                            (pl.col("resource") != "finngen")
                            & (pl.col("resource") != "ukbb")
                            & (pl.col("data_type") == "eQTL")
                        )
                    ) > 0
                    other_sqtl = len(
                        gene_coloc.filter(pl.col("data_type") == "sQTL")
                    ) > 0
                    other_pqtl = len(
                        gene_coloc.filter(
                            (pl.col("resource") != "finngen")
                            & (pl.col("resource") != "ukbb")
                            & (pl.col("data_type") == "pQTL")
                        )
                    ) > 0

            # check caQTL evidence via peak-to-gene links
            # caQTLs have peak IDs in trait column, not gene symbols
            if peak_to_gene_df is not None and colocalization_df is not None:
                # find peaks linked to this gene
                gene_peaks = peak_to_gene_df.filter(pl.col("symbol") == gene.gene_symbol)
                if len(gene_peaks) > 0:
                    # check if any of these peaks have FinnGen caQTL colocalization
                    # in the same cell type
                    for peak_row in gene_peaks.iter_rows(named=True):
                        peak_id = peak_row["peak_id"]
                        cell_type = peak_row["cell_type"]
                        # check colocalization data for this peak/cell_type combo
                        matching_coloc = colocalization_df.filter(
                            (pl.col("trait") == peak_id)
                            & (pl.col("cell_type") == cell_type)
                            & (pl.col("data_type") == "caQTL")
                            & (pl.col("resource") == "finngen")
                        )
                        if len(matching_coloc) > 0:
                            finngen_caqtl = True
                            break

            # has_caqtl from _has_qtl_evidence is always false for caQTLs since
            # trait column contains peak IDs, not gene symbols - use finngen_caqtl instead
            evidence = GeneEvidence(
                gene_symbol=gene.gene_symbol,
                association_id=association_id,
                tier=tiers[gene.gene_symbol],
                culprit_probability=probabilities[gene.gene_symbol],
                has_coding_variant=has_coding,
                has_eqtl=has_eqtl,
                has_pqtl=has_pqtl,
                has_sqtl=has_sqtl,
                has_caqtl=finngen_caqtl,
                has_cascade=finngen_eqtl and finngen_caqtl,
                finngen_eqtl=finngen_eqtl,
                finngen_caqtl=finngen_caqtl,
                finngen_pqtl=finngen_pqtl,
                ukbb_pqtl=ukbb_pqtl,
                other_eqtl=other_eqtl,
                other_sqtl=other_sqtl,
                other_pqtl=other_pqtl,
                is_nearest=gene.gene_symbol in nearest_genes,
                distance_bp=gene.distance_to_position(lead_variant_pos),
            )

            scores.add_gene_evidence(evidence)

        logger.debug(
            f"Scored {len(genes)} genes for {association_id}: "
            f"{len(scores.get_genes_by_tier(GeneTier.TIER1))} tier1, "
            f"{len(scores.get_genes_by_tier(GeneTier.TIER2))} tier2, "
            f"{len(scores.get_genes_by_tier(GeneTier.TIER3))} tier3"
        )

        return scores
