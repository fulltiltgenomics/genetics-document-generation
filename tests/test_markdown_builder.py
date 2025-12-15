"""Tests for markdown builder utilities."""

import polars as pl

from src.generators.markdown_builder import (
    escape_markdown,
    generate_markdown_table,
    p_val_repr,
)


def test_escape_markdown():
    """Test markdown character escaping."""
    assert escape_markdown("normal text") == "normal text"
    assert escape_markdown("text | with | pipes") == "text \\| with \\| pipes"
    assert escape_markdown(123) == "123"


def test_generate_markdown_table():
    """Test markdown table generation."""
    df = pl.DataFrame({
        "col1": ["a", "b", "c"],
        "col2": [1, 2, 3],
        "col3": ["x|y", "z", "w"],
    })

    table = generate_markdown_table(df)

    assert "| col1 | col2 | col3 |" in table
    assert "| --- | --- | --- |" in table
    assert "| a | 1 | x\\|y |" in table
    assert "| b | 2 | z |" in table
    assert "| c | 3 | w |" in table


def test_generate_markdown_table_empty():
    """Test markdown table generation with empty DataFrame."""
    df = pl.DataFrame()
    table = generate_markdown_table(df)
    assert table == "*No data available*\n"


def test_generate_markdown_table_none():
    """Test markdown table generation with None."""
    table = generate_markdown_table(None)
    assert table == "*No data available*\n"


def test_p_val_repr():
    """Test p-value representation from mlog10p."""
    # test None
    assert p_val_repr(None) == "NA"

    # test zero or negative (p = 1)
    assert p_val_repr(0) == "1"
    assert p_val_repr(-1) == "1"

    # test small mlog10p values (regular p-value format)
    assert p_val_repr(1) == "1.00e-01"
    assert p_val_repr(2) == "1.00e-02"

    # test large mlog10p values (very small p-values, should use exponential format)
    result = p_val_repr(50)
    assert "e-" in result

    result = p_val_repr(300)
    assert "e-" in result


def test_generate_markdown_table_with_mlog10p():
    """Test markdown table generation with mlog10p column conversion."""
    df = pl.DataFrame({
        "gene": ["GENE1", "GENE2"],
        "mlog10p": [5.0, 10.0],
        "beta": [0.5, -0.3],
    })

    table = generate_markdown_table(df)

    # check that p_value column is in the header instead of mlog10p
    assert "p_value" in table
    assert "mlog10p" not in table

    # check that p-values are converted
    assert "1.00e-05" in table or "1.0e-05" in table
    assert "1.00e-10" in table or "1.0e-10" in table

    # check that other columns are preserved
    assert "gene" in table
    assert "beta" in table
    assert "GENE1" in table
    assert "GENE2" in table


def test_generate_markdown_table_with_mlog10p_prefix():
    """Test markdown table handles columns starting with mlog10p (like gene_based)."""
    df = pl.DataFrame({
        "gene": ["GENE1", "GENE2"],
        "mlog10p_burden": [5.0, 10.0],
        "mlog10p_skat": [4.0, 8.0],
        "beta": [0.5, -0.3],
    })

    table = generate_markdown_table(df)

    # check that p_value columns are in the header instead of mlog10p
    assert "p_value_burden" in table
    assert "p_value_skat" in table
    assert "mlog10p_burden" not in table
    assert "mlog10p_skat" not in table

    # check that p-values are converted
    assert "1.00e-05" in table  # from mlog10p_burden = 5
    assert "1.00e-10" in table  # from mlog10p_burden = 10

    # check that other columns are preserved
    assert "gene" in table
    assert "beta" in table
