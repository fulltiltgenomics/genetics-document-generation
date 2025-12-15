"""Gene-related data models."""

from dataclasses import dataclass


@dataclass
class Gene:
    """Represents a gene with its basic information."""

    gene_id: str
    gene_symbol: str
    chr: str
    start: int
    end: int
    strand: str

    @property
    def tss(self) -> int:
        """Transcription start site (TSS) of the gene.

        Returns start position for plus strand genes, end position for minus strand genes.
        """
        return self.start if self.strand == "+" else self.end

    def distance_to_position(self, pos: int) -> int:
        """Calculate distance from a position to the nearest gene boundary.

        Args:
            pos: Chromosome position

        Returns:
            Distance in base pairs (0 if position overlaps gene)
        """
        if self.start <= pos <= self.end:
            return 0
        return min(abs(pos - self.start), abs(pos - self.end))

    def overlaps_position(self, pos: int) -> bool:
        """Check if a position overlaps this gene.

        Args:
            pos: Chromosome position

        Returns:
            True if position overlaps gene
        """
        return self.start <= pos <= self.end
