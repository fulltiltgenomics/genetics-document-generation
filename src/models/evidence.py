"""Evidence and tier scoring models."""

from dataclasses import dataclass, field
from enum import Enum, IntEnum

import polars as pl


class GeneTier(IntEnum):
    """Gene tier classification."""

    TIER1 = 1  # coding variant evidence
    TIER2 = 2  # QTL evidence
    TIER3 = 3  # no specific evidence


class EvidenceType(Enum):
    """Evidence types for V2G (variant-to-gene) routing."""

    CODING_LOF = "coding_lof"
    CODING_MISSENSE = "coding_missense"
    EQTL = "eqtl"
    SQTL = "sqtl"
    CAQTL = "caqtl"
    PQTL = "pqtl"


@dataclass
class GeneEvidence:
    """Evidence for a gene in an association."""

    gene_symbol: str
    association_id: str
    tier: GeneTier
    score: float  # V2G posterior probability
    has_coding_variant: bool = False
    has_eqtl: bool = False
    has_pqtl: bool = False
    has_sqtl: bool = False
    has_caqtl: bool = False
    has_cascade: bool = False
    finngen_eqtl: bool = False
    finngen_caqtl: bool = False
    finngen_pqtl: bool = False
    ukbb_pqtl: bool = False
    other_eqtl: bool = False
    other_sqtl: bool = False
    other_pqtl: bool = False
    is_nearest: bool = False
    distance_bp: int = 0
    peak_to_gene_data: pl.DataFrame | None = None

    @property
    def has_tier2_evidence(self) -> bool:
        """Check if gene has any tier 2 evidence (QTL evidence)."""
        return self.has_eqtl or self.has_pqtl or self.has_caqtl or self.has_sqtl


@dataclass
class AssociationGeneScores:
    """Scores for all genes in an association."""

    association_id: str
    gene_evidence: dict[str, GeneEvidence] = field(default_factory=dict)

    def add_gene_evidence(self, evidence: GeneEvidence) -> None:
        """Add evidence for a gene.

        Args:
            evidence: Gene evidence to add
        """
        self.gene_evidence[evidence.gene_symbol] = evidence

    def get_genes_by_tier(self, tier: GeneTier) -> list[str]:
        """Get list of genes in a specific tier.

        Args:
            tier: Tier to filter by

        Returns:
            List of gene symbols in the tier
        """
        return [
            gene for gene, evidence in self.gene_evidence.items() if evidence.tier == tier
        ]
