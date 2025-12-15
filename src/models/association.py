"""Association and credible set data models."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from .gene import Gene


@dataclass
class Association:
    """Represents a genetic association (credible set)."""

    cs_id: str
    chr: str
    variants: pl.DataFrame
    lead_variant_pos: int
    lead_variant_beta: float
    lead_variant_af: float
    left_boundary: int
    right_boundary: int
    genes: list["Gene"] = field(default_factory=list)
    colocalization_data: pl.DataFrame | None = None
    peak_to_gene_data: pl.DataFrame | None = None

    @property
    def gene_symbols(self) -> list[str]:
        """Get list of gene symbols in this association.

        Returns:
            List of gene symbols
        """
        return [g.gene_symbol for g in self.genes]

    @property
    def is_coding(self) -> bool:
        """Check if association contains coding variants above PIP threshold.

        This is determined during evidence scoring and stored in the variants DataFrame.
        """
        return "is_coding_above_threshold" in self.variants.columns and any(
            self.variants["is_coding_above_threshold"]
        )

    @property
    def risk_type(self) -> str:
        """Determine if association is protective or risk.

        Returns:
            'protective' or 'risk'
        """
        # protective if beta < 0 and af < 0.5 OR beta > 0 and af > 0.5
        if (self.lead_variant_beta < 0 and self.lead_variant_af < 0.5) or (
            self.lead_variant_beta > 0 and self.lead_variant_af > 0.5
        ):
            return "protective"
        return "risk"

    @property
    def coding_status(self) -> str:
        """Get coding status of the association.

        Returns:
            'coding' or 'non-coding'
        """
        return "coding" if self.is_coding else "non-coding"
