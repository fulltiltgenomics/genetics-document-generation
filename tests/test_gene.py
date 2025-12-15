"""Tests for gene model."""


from src.models.gene import Gene


def test_gene_tss_plus_strand():
    """Test TSS calculation for plus strand gene."""
    gene = Gene(
        gene_id="ENSG00000000001",
        gene_symbol="GENE1",
        chr="1",
        start=1000,
        end=2000,
        strand="+",
    )
    assert gene.tss == 1000


def test_gene_tss_minus_strand():
    """Test TSS calculation for minus strand gene."""
    gene = Gene(
        gene_id="ENSG00000000002",
        gene_symbol="GENE2",
        chr="1",
        start=1000,
        end=2000,
        strand="-",
    )
    assert gene.tss == 2000


def test_distance_to_position_overlapping():
    """Test distance when position overlaps gene."""
    gene = Gene(
        gene_id="ENSG00000000001",
        gene_symbol="GENE1",
        chr="1",
        start=1000,
        end=2000,
        strand="+",
    )
    assert gene.distance_to_position(1500) == 0
    assert gene.distance_to_position(1000) == 0
    assert gene.distance_to_position(2000) == 0


def test_distance_to_position_upstream():
    """Test distance when position is upstream of gene."""
    gene = Gene(
        gene_id="ENSG00000000001",
        gene_symbol="GENE1",
        chr="1",
        start=1000,
        end=2000,
        strand="+",
    )
    assert gene.distance_to_position(500) == 500
    assert gene.distance_to_position(0) == 1000


def test_distance_to_position_downstream():
    """Test distance when position is downstream of gene."""
    gene = Gene(
        gene_id="ENSG00000000001",
        gene_symbol="GENE1",
        chr="1",
        start=1000,
        end=2000,
        strand="+",
    )
    assert gene.distance_to_position(2500) == 500
    assert gene.distance_to_position(3000) == 1000


def test_overlaps_position_true():
    """Test overlaps_position returns True when position is within gene."""
    gene = Gene(
        gene_id="ENSG00000000001",
        gene_symbol="GENE1",
        chr="1",
        start=1000,
        end=2000,
        strand="+",
    )
    assert gene.overlaps_position(1500) is True
    assert gene.overlaps_position(1000) is True
    assert gene.overlaps_position(2000) is True


def test_overlaps_position_false():
    """Test overlaps_position returns False when position is outside gene."""
    gene = Gene(
        gene_id="ENSG00000000001",
        gene_symbol="GENE1",
        chr="1",
        start=1000,
        end=2000,
        strand="+",
    )
    assert gene.overlaps_position(999) is False
    assert gene.overlaps_position(2001) is False
    assert gene.overlaps_position(500) is False
