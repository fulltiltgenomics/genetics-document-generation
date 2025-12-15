"""Utilities for generating GitHub-flavored markdown tables and content."""

import math
import re

import polars as pl

from ..models.evidence import AssociationGeneScores


def _parse_cs_id_sort_key(cs_id: str) -> tuple[int, int, int]:
    """Parse credible set ID into sortable components.

    Args:
        cs_id: Credible set ID in format chrX:start-end_number

    Returns:
        Tuple of (chromosome_num, position, set_number) for sorting
    """
    match = re.match(r"chr(\d+|X|Y):(\d+)-\d+_(\d+)", cs_id)
    if not match:
        return (999, 0, 0)

    chr_str, pos_str, num_str = match.groups()
    # convert X->23, Y->24 for sorting
    if chr_str == "X":
        chr_num = 23
    elif chr_str == "Y":
        chr_num = 24
    else:
        chr_num = int(chr_str)

    return (chr_num, int(pos_str), int(num_str))


# column configurations for all report tables
# "columns": list of columns to include (None = all), "rename": dict of old->new names
TABLE_COLUMNS: dict[str, dict] = {
    # Colocalization tables
    "eQTL": {
        "columns": [
            "resource",
            "version",
            "dataset",
            "trait",
            "cell_type",
            "hit_beta",
            "hit_mlog10p",
            "PP.H4.abf",
            "cs_overlap",
        ],
        "rename": {"trait": "gene"},
    },
    "pQTL": {
        "columns": [
            "resource",
            "version",
            "dataset",
            "trait",
            "cell_type",
            "hit_beta",
            "hit_mlog10p",
            "PP.H4.abf",
            "cs_overlap",
        ],
        "rename": {"trait": "protein"},
    },
    "sQTL": {
        "columns": [
            "resource",
            "version",
            "dataset",
            "trait",
            "cell_type",
            "hit_beta",
            "hit_mlog10p",
            "PP.H4.abf",
            "cs_overlap",
        ],
        "rename": {"trait": "gene"},
    },
    "caQTL": {
        "columns": [
            "resource",
            "version",
            "dataset",
            "trait",
            "cell_type",
            "hit_beta",
            "hit_mlog10p",
            "PP.H4.abf",
            "cs_overlap",
            "linked_genes",
        ],
        "rename": {"trait": "peak_id"},
    },
    "GWAS": {
        "columns": [
            "resource",
            "version",
            "dataset",
            "trait",
            "hit_beta",
            "hit_mlog10p",
            "PP.H4.abf",
            "cs_overlap",
        ],
        "rename": {},
    },
    # Other tables
    "variants": {
        "columns": [
            "chr",
            "pos",
            "ref",
            "alt",
            "pip",
            "af",
            "beta",
            "mlog10p",
            "gene_most_severe",
            "most_severe",
        ],
        "rename": {},
    },
    "exome_results": {
        "columns": [
            "resource",
            "trait",
            "variant",
            "gene",
            "annotation",
            "beta",
            "mlog10p",
        ],
        "rename": {},
    },
    "gene_based": {
        "columns": [
            "dataset",
            "trait",
            "gene",
            "annotation",
            "mlog10p_burden",
            "beta",
            "se",
            "mlog10p_skat",
            "mlog10p_skato",
            "total_variants_pheno",
        ],
        "rename": {},
    },
    "gene_disease": {
        "columns": [
            "resource",
            "gene_symbol",
            "disease_curie",
            "disease_title",
            "classification",
            "mode_of_inheritance",
            "submitter",
        ],
        "rename": {},
    },
    # TODO gtex and hpa separately
    "expression": {
        "columns": [
            "dataset",
            "gene_name",
            "tissue_cell",
            "level",
        ],
        "rename": {},
    },
    "pqtl_associations": {
        "columns": [
            "dataset",
            "data_type",
            "trait",
            "cell_type",
            "chr",
            "pos",
            "ref",
            "alt",
            "mlog10p",
            "beta",
            "pip",
            "cs_size",
            "aaf",
            "most_severe",
            "gene_most_severe",
        ],
        "rename": {"trait": "gene"},
    },
}


def select_table_columns(
    df: pl.DataFrame | None, table_type: str
) -> pl.DataFrame | None:
    """Select and rename columns based on TABLE_COLUMNS config.

    Args:
        df: Input DataFrame
        table_type: Table type key from TABLE_COLUMNS

    Returns:
        DataFrame with selected and renamed columns, or None if empty
    """
    if df is None or len(df) == 0:
        return None

    if table_type not in TABLE_COLUMNS:
        return df

    config = TABLE_COLUMNS[table_type]

    if config["columns"] is not None:
        available_cols = [col for col in config["columns"] if col in df.columns]
        if available_cols:
            df = df.select(available_cols)

    if config.get("rename"):
        rename_map = {k: v for k, v in config["rename"].items() if k in df.columns}
        if rename_map:
            df = df.rename(rename_map)

    return df


def p_val_repr(mlog10p: float | None) -> str:
    """Convert -log10(p-value) to p-value string representation.

    Args:
        mlog10p: -log10(p-value) or None

    Returns:
        String representation of p-value
    """
    if mlog10p is None or mlog10p == "NA" or mlog10p == "":
        return "NA"
    mlog10p = float(mlog10p)
    if mlog10p <= 0:
        return "1"
    p = 10 ** (-mlog10p)
    if p == 0:
        digits = round(1000 * 10 ** (-(mlog10p - math.floor(mlog10p)))) / 100
        exp = math.ceil(mlog10p)
        return f"{digits}e-{exp}"
    return f"{p:.2e}"


def escape_markdown(text: str) -> str:
    """Escape special markdown characters.

    Args:
        text: Text to escape

    Returns:
        Escaped text
    """
    if not isinstance(text, str):
        return str(text)

    # escape pipe characters in table cells
    return text.replace("|", "\\|")


def generate_markdown_table(df: pl.DataFrame, table_type: str | None = None) -> str:
    """Generate GitHub-flavored markdown table from DataFrame.

    If the DataFrame contains a column named "mlog10p", it will be converted
    to a p-value representation.

    Args:
        df: DataFrame to convert
        table_type: Optional table type key to apply column selection/renaming

    Returns:
        Markdown table string
    """
    if table_type:
        df = select_table_columns(df, table_type)

    if df is None or len(df) == 0:
        return "*No data available*\n"

    # check if we need to convert any mlog10p columns to p-value
    mlog10p_cols = [
        col
        for col in df.columns
        if col.endswith("mlog10p") or col.startswith("mlog10p")
    ]

    if mlog10p_cols:
        # save original column order
        original_cols = df.columns

        # create p-value columns for each mlog10p column
        for mlog10p_col in mlog10p_cols:
            p_value_col = mlog10p_col.replace("mlog10p", "p_value")
            df = df.with_columns(
                pl.col(mlog10p_col)
                .map_elements(p_val_repr, return_dtype=pl.Utf8)
                .alias(p_value_col)
            )

        # create new column list with p_value columns replacing mlog10p columns
        columns = [
            col.replace("mlog10p", "p_value")
            if col.endswith("mlog10p") or col.startswith("mlog10p")
            else col
            for col in original_cols
        ]

        # select columns in the desired order
        df = df.select(columns)
    else:
        columns = df.columns

    # generate header
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join([" --- " for _ in columns]) + "|"

    # generate rows
    rows = []
    for row_dict in df.iter_rows(named=True):
        row_values = [escape_markdown(str(row_dict.get(col, ""))) for col in columns]
        rows.append("| " + " | ".join(row_values) + " |")

    return "\n".join([header, separator] + rows) + "\n"


def generate_gene_summary_table(
    associations: list,
    scores_by_association: dict[str, AssociationGeneScores],
) -> str:
    """Generate gene summary table for phenotype report.

    Args:
        associations: List of Association objects
        scores_by_association: Dict mapping association IDs to gene scores

    Returns:
        Markdown table string
    """
    if not associations:
        return "*No associations found*\n"

    # sort associations by chromosome, position, and set number
    sorted_associations = sorted(
        associations, key=lambda a: _parse_cs_id_sort_key(a.cs_id)
    )

    # build table data
    rows = []
    for association in sorted_associations:
        scores = scores_by_association.get(association.cs_id)
        if not scores:
            continue

        for gene_symbol, evidence in scores.gene_evidence.items():
            # determine tier markers
            tier1 = "X" if evidence.tier == 1 else ""
            tier2 = "X" if evidence.tier == 2 else ""
            tier3 = "X" if evidence.tier == 3 else ""

            # determine evidence markers
            cascade = "X" if evidence.has_cascade else ""
            fg_eqtl = "X" if evidence.finngen_eqtl else ""
            fg_caqtl = "X" if evidence.finngen_caqtl else ""
            fg_pqtl = "X" if evidence.finngen_pqtl else ""
            ukbb_pqtl = "X" if evidence.ukbb_pqtl else ""
            other_eqtl = "X" if evidence.other_eqtl else ""
            other_sqtl = "X" if evidence.other_sqtl else ""
            other_pqtl = "X" if evidence.other_pqtl else ""
            nearest = "X" if evidence.is_nearest else ""

            # cs_id with risk type
            cs_label = f"{association.cs_id} ({association.risk_type})"

            row = {
                "Credible set ID": cs_label,
                "Gene": gene_symbol,
                "Score": f"{evidence.culprit_probability:.2f}",
                "TIER1": tier1,
                "TIER2": tier2,
                "TIER3": tier3,
                "CASCADE": cascade,
                "FinnGen eQTL": fg_eqtl,
                "FinnGen caQTL": fg_caqtl,
                "FinnGen pQTL": fg_pqtl,
                "UKBB pQTL": ukbb_pqtl,
                "Other eQTL": other_eqtl,
                "Other sQTL": other_sqtl,
                "Other pQTL": other_pqtl,
                "Nearest": nearest,
                "Distance (bp)": str(evidence.distance_bp),
            }
            rows.append(row)

    if not rows:
        return "*No genes found*\n"

    # convert to DataFrame and generate table
    df = pl.DataFrame(rows)
    return generate_markdown_table(df)


def generate_variants_table(variants_df: pl.DataFrame) -> str:
    """Generate variants table for an association.

    Args:
        variants_df: DataFrame with variant data

    Returns:
        Markdown table string
    """
    return generate_markdown_table(variants_df, "variants")


def generate_colocalization_table(
    coloc_df: pl.DataFrame | None,
    table_type: str | None = None,
) -> str:
    """Generate colocalization table.

    Args:
        coloc_df: DataFrame with colocalization data
        table_type: Optional table type key for column selection/renaming

    Returns:
        Markdown content with table
    """
    return generate_markdown_table(coloc_df, table_type)


def generate_caqtl_table_with_genes(
    caqtl_df: pl.DataFrame | None,
    peak_to_gene_df: pl.DataFrame | None,
) -> str:
    """Generate caQTL colocalization table with linked genes.

    Args:
        caqtl_df: DataFrame with caQTL colocalization data
        peak_to_gene_df: DataFrame with peak-to-gene links (already filtered by cell type)

    Returns:
        Markdown content with table
    """
    if caqtl_df is None or len(caqtl_df) == 0:
        return "*No data available*\n"

    if peak_to_gene_df is not None and len(peak_to_gene_df) > 0:
        # join caQTL data with peak-to-gene to add linked_genes column
        p2g_grouped = peak_to_gene_df.group_by(["peak_id", "cell_type"]).agg(
            pl.col("symbol").str.concat(", ").alias("linked_genes")
        )
        caqtl_df = caqtl_df.join(
            p2g_grouped,
            left_on=["trait", "cell_type"],
            right_on=["peak_id", "cell_type"],
            how="left",
        )
        if "linked_genes" in caqtl_df.columns:
            caqtl_df = caqtl_df.with_columns(pl.col("linked_genes").fill_null(""))

    return generate_markdown_table(caqtl_df, "caQTL")


def format_phenotype_list(phenotypes: list[str]) -> str:
    """Format list of phenotypes for LLM prompt.

    Args:
        phenotypes: List of phenotype names

    Returns:
        Formatted string
    """
    return "\n".join(f"- {p}" for p in phenotypes)


def format_gene_list(genes: list[str]) -> str:
    """Format list of genes for LLM prompt.

    Args:
        genes: List of gene symbols

    Returns:
        Formatted string
    """
    return ", ".join(genes)
