"""Gene tier assignment and probability scoring."""

import math

import polars as pl

from ..config import Config
from ..models.evidence import AssociationGeneScores, EvidenceType, GeneEvidence, GeneTier
from ..models.gene import Gene
from ..utils.logging import get_logger

logger = get_logger()


# LoF consequences (high impact)
LOF_CONSEQUENCES = {
    "frameshift_variant",
    "stop_gained",
    "stop_lost",
    "start_lost",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "transcript_ablation",
}

# missense/protein-altering consequences
MISSENSE_CONSEQUENCES = {
    "missense_variant",
    "protein_altering_variant",
}

# other coding consequences (lower impact than LoF or missense)
OTHER_CODING_CONSEQUENCES = {
    "inframe_insertion",
    "inframe_deletion",
    "incomplete_terminal_codon_variant",
    "coding_sequence_variant",
}

# combined for tier 1 check
CODING_CONSEQUENCES = LOF_CONSEQUENCES | MISSENSE_CONSEQUENCES | OTHER_CODING_CONSEQUENCES


class EvidenceScorer:
    """Assigns tiers and calculates culprit probabilities for genes."""

    def __init__(self, config: Config):
        """Initialize evidence scorer.

        Args:
            config: Application configuration
        """
        self._config = config

    def _has_coding_variant(self, gene_symbol: str, variants_df: pl.DataFrame) -> bool:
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
        has_eqtl, has_pqtl, has_sqtl, _ = self._has_qtl_evidence(gene_symbol, colocalization_df)
        has_caqtl = self._has_caqtl_via_peak_to_gene(
            gene_symbol, colocalization_df, peak_to_gene_df
        )
        if has_eqtl or has_pqtl or has_sqtl or has_caqtl:
            return GeneTier.TIER2

        # tier 3: no specific evidence
        return GeneTier.TIER3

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
        scores = AssociationGeneScores(association_id=association_id)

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

        # compute V2G scores
        v2g_scorer = V2GScorer(self._config)
        v2g_scores = v2g_scorer.compute_gene_posteriors(
            genes, variants_df, colocalization_df, peak_to_gene_df
        )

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
                    finngen_eqtl = (
                        len(
                            gene_coloc.filter(
                                (pl.col("resource") == "finngen") & (pl.col("data_type") == "eQTL")
                            )
                        )
                        > 0
                    )
                    finngen_pqtl = (
                        len(
                            gene_coloc.filter(
                                (pl.col("resource") == "finngen") & (pl.col("data_type") == "pQTL")
                            )
                        )
                        > 0
                    )
                    ukbb_pqtl = (
                        len(
                            gene_coloc.filter(
                                (pl.col("resource") == "ukbb") & (pl.col("data_type") == "pQTL")
                            )
                        )
                        > 0
                    )
                    other_eqtl = (
                        len(
                            gene_coloc.filter(
                                (pl.col("resource") != "finngen")
                                & (pl.col("resource") != "ukbb")
                                & (pl.col("data_type") == "eQTL")
                            )
                        )
                        > 0
                    )
                    other_sqtl = len(gene_coloc.filter(pl.col("data_type") == "sQTL")) > 0
                    other_pqtl = (
                        len(
                            gene_coloc.filter(
                                (pl.col("resource") != "finngen")
                                & (pl.col("resource") != "ukbb")
                                & (pl.col("data_type") == "pQTL")
                            )
                        )
                        > 0
                    )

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
                score=v2g_scores.get(gene.gene_symbol, 0.0),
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


class V2GScorer:
    """Implements evidence-weighted variant-to-gene routing.

    Computes gene posterior probabilities using:
    1. Per-variant weights: w_ij = prior_i * product_k(1 + (lambda_k - 1) * e_ijk)
    2. Routing: P(gene_i | variant_j) = w_ij / sum_g(w_gj)
    3. Posterior: P(gene_i | Data) = sum_j(PIP_j * P(gene_i | variant_j))
    """

    def __init__(self, config: Config):
        """Initialize V2G scorer.

        Args:
            config: Application configuration
        """
        self._config = config
        self._enrichment_factors = {
            EvidenceType.CODING_LOF: config.v2g_enrichment_coding_lof,
            EvidenceType.CODING_MISSENSE: config.v2g_enrichment_coding_missense,
            EvidenceType.EQTL: config.v2g_enrichment_eqtl,
            EvidenceType.SQTL: config.v2g_enrichment_sqtl,
            EvidenceType.CAQTL: config.v2g_enrichment_caqtl,
            EvidenceType.PQTL: config.v2g_enrichment_pqtl,
        }

    def _compute_gene_prior(
        self,
        gene: Gene,
        variant_pos: int,
        all_genes: list[Gene],
    ) -> float:
        """Compute gene-level prior probability.

        Args:
            gene: Gene object
            variant_pos: Variant position
            all_genes: All genes in the region (for normalization)

        Returns:
            Prior probability for this gene
        """
        if self._config.v2g_prior_mode == "uniform":
            return 1.0 / len(all_genes)

        # distance-based prior with exponential decay
        distance = gene.distance_to_position(variant_pos)
        decay_rate = self._config.v2g_distance_decay_rate
        raw_prior = math.exp(-decay_rate * distance)

        # normalize across all genes for this variant
        total_raw = sum(
            math.exp(-decay_rate * g.distance_to_position(variant_pos)) for g in all_genes
        )
        return raw_prior / total_raw if total_raw > 0 else 1.0 / len(all_genes)

    def _get_evidence_strength(
        self,
        variant_row: dict,
        gene_symbol: str,
        evidence_type: EvidenceType,
        colocalization_df: pl.DataFrame | None,
        peak_to_gene_df: pl.DataFrame | None,
    ) -> float:
        """Get evidence strength e_ijk for a variant-gene-evidence combination.

        Args:
            variant_row: Variant data as dict
            gene_symbol: Gene symbol
            evidence_type: Type of evidence
            colocalization_df: Colocalization data
            peak_to_gene_df: Peak-to-gene links

        Returns:
            Evidence strength (0-1)
        """
        is_binary = self._config.v2g_evidence_mode == "binary"

        if evidence_type == EvidenceType.CODING_LOF:
            if variant_row.get("gene_most_severe") == gene_symbol:
                consequence = variant_row.get("most_severe", "")
                if consequence in LOF_CONSEQUENCES:
                    if is_binary:
                        return 1.0
                    return float(variant_row.get("pip", 0))
            return 0.0

        if evidence_type == EvidenceType.CODING_MISSENSE:
            if variant_row.get("gene_most_severe") == gene_symbol:
                consequence = variant_row.get("most_severe", "")
                # include other coding consequences with missense enrichment
                if consequence in MISSENSE_CONSEQUENCES or consequence in OTHER_CODING_CONSEQUENCES:
                    if is_binary:
                        return 1.0
                    return float(variant_row.get("pip", 0))
            return 0.0

        if evidence_type in {EvidenceType.EQTL, EvidenceType.PQTL, EvidenceType.SQTL}:
            if colocalization_df is None or len(colocalization_df) == 0:
                return 0.0

            data_type_map = {
                EvidenceType.EQTL: "eQTL",
                EvidenceType.PQTL: "pQTL",
                EvidenceType.SQTL: "sQTL",
            }

            gene_qtl = colocalization_df.filter(
                (pl.col("trait") == gene_symbol)
                & (pl.col("data_type") == data_type_map[evidence_type])
            )

            if len(gene_qtl) == 0:
                return 0.0

            if is_binary:
                return 1.0

            # use max H4 as continuous evidence strength
            if "PP.H4.abf" in gene_qtl.columns:
                h4_values = gene_qtl["PP.H4.abf"].to_list()
                h4_floats = [float(h) for h in h4_values if h != "NA" and h is not None]
                return max(h4_floats) if h4_floats else 1.0
            return 1.0

        if evidence_type == EvidenceType.CAQTL:
            if peak_to_gene_df is None or colocalization_df is None:
                return 0.0
            if len(peak_to_gene_df) == 0 or len(colocalization_df) == 0:
                return 0.0

            gene_peaks = peak_to_gene_df.filter(pl.col("symbol") == gene_symbol)
            if len(gene_peaks) == 0:
                return 0.0

            # check if any peak has caQTL colocalization in same cell type
            for peak_row in gene_peaks.iter_rows(named=True):
                peak_id = peak_row["peak_id"]
                cell_type = peak_row["cell_type"]
                matching_coloc = colocalization_df.filter(
                    (pl.col("trait") == peak_id)
                    & (pl.col("cell_type") == cell_type)
                    & (pl.col("data_type") == "caQTL")
                )
                if len(matching_coloc) > 0:
                    if is_binary:
                        return 1.0
                    # use max H4 as continuous evidence strength
                    if "PP.H4.abf" in matching_coloc.columns:
                        h4_values = matching_coloc["PP.H4.abf"].to_list()
                        h4_floats = [float(h) for h in h4_values if h != "NA" and h is not None]
                        return max(h4_floats) if h4_floats else 1.0
                    return 1.0

            return 0.0

        return 0.0

    def _compute_variant_gene_weight(
        self,
        variant_row: dict,
        gene: Gene,
        all_genes: list[Gene],
        colocalization_df: pl.DataFrame | None,
        peak_to_gene_df: pl.DataFrame | None,
    ) -> float:
        """Compute weight w_ij for a variant-gene pair.

        Formula: w_ij = prior_i * product_k(1 + (lambda_k - 1) * e_ijk)

        Args:
            variant_row: Variant data as dict
            gene: Gene object
            all_genes: All genes in the region
            colocalization_df: Colocalization data
            peak_to_gene_df: Peak-to-gene links

        Returns:
            Raw weight w_ij
        """
        variant_pos = variant_row.get("pos", 0)

        # compute prior
        prior = self._compute_gene_prior(gene, variant_pos, all_genes)

        # compute evidence contributions and product
        weight_multiplier = 1.0

        for evidence_type in EvidenceType:
            e_ijk = self._get_evidence_strength(
                variant_row,
                gene.gene_symbol,
                evidence_type,
                colocalization_df,
                peak_to_gene_df,
            )

            if e_ijk > 0:
                lambda_k = self._enrichment_factors[evidence_type]
                weight_multiplier *= 1 + (lambda_k - 1) * e_ijk

        return prior * weight_multiplier

    def compute_gene_posteriors(
        self,
        genes: list[Gene],
        variants_df: pl.DataFrame,
        colocalization_df: pl.DataFrame | None,
        peak_to_gene_df: pl.DataFrame | None,
    ) -> dict[str, float]:
        """Compute posterior probabilities for all genes.

        Steps:
        1. Compute w_ij for all variant-gene pairs
        2. Normalize to get P(gene_i | variant_j)
        3. Marginalize: P(gene_i | Data) = sum_j(PIP_j * P(gene_i | variant_j))

        Args:
            genes: List of genes in the association
            variants_df: Variants DataFrame
            colocalization_df: Colocalization data
            peak_to_gene_df: Peak-to-gene links

        Returns:
            Dict mapping gene symbols to posterior probabilities
        """
        if not genes or variants_df is None or len(variants_df) == 0:
            return {}

        # accumulate posteriors across variants
        posteriors: dict[str, float] = {g.gene_symbol: 0.0 for g in genes}

        for variant_row in variants_df.iter_rows(named=True):
            pip = float(variant_row.get("pip", 0))
            if pip <= 0:
                continue

            # compute weights for all genes for this variant
            weights = {}
            for gene in genes:
                w_ij = self._compute_variant_gene_weight(
                    variant_row,
                    gene,
                    genes,
                    colocalization_df,
                    peak_to_gene_df,
                )
                weights[gene.gene_symbol] = w_ij

            # normalize weights to get P(gene | variant)
            total_weight = sum(weights.values())
            if total_weight > 0:
                for gene_symbol, w_ij in weights.items():
                    p_gene_given_variant = w_ij / total_weight
                    posteriors[gene_symbol] += pip * p_gene_given_variant

        # scale posteriors to sum to 0.95 (assuming 95% probability causal gene is among considered genes)
        total = sum(posteriors.values())
        if total > 0:
            scale_factor = 0.95 / total
            posteriors = {g: p * scale_factor for g, p in posteriors.items()}

        logger.debug(
            f"V2G posteriors computed for {len(genes)} genes: "
            f"max={max(posteriors.values()):.4f}, "
            f"sum={sum(posteriors.values()):.4f}"
        )

        return posteriors
