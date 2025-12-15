"""Gene report generator."""

import asyncio
from datetime import datetime
from pathlib import Path

import aiofiles
import polars as pl
from jinja2 import Environment, FileSystemLoader

from ..clients.llm_client import LLMClient
from ..config import Config
from ..utils.logging import get_logger
from .markdown_builder import generate_markdown_table

logger = get_logger()


def _extract_pqtl_genes(pqtl_df: pl.DataFrame | None) -> list[str]:
    """Extract unique genes from pQTL associations data.

    Args:
        pqtl_df: DataFrame with pQTL associations containing gene_most_severe column

    Returns:
        List of unique gene symbols, excluding NA values
    """
    if pqtl_df is None or len(pqtl_df) == 0:
        return []

    if "gene_most_severe" not in pqtl_df.columns:
        return []

    genes = (
        pqtl_df.select("gene_most_severe")
        .unique()
        .filter(pl.col("gene_most_severe") != "NA")
        .filter(pl.col("gene_most_severe").is_not_null())
        .to_series()
        .to_list()
    )

    return sorted(genes)


class GeneReportGenerator:
    """Generates gene documents from processed data."""

    def __init__(self, config: Config, llm_client: LLMClient):
        """Initialize gene report generator.

        Args:
            config: Application configuration
            llm_client: LLM client instance
        """
        self._config = config
        self._llm = llm_client

        # setup Jinja2 environment
        template_dir = Path(__file__).parent.parent / "templates" / "documents"
        self._jinja_env = Environment(loader=FileSystemLoader(str(template_dir)))

    async def generate_report(
        self,
        gene_symbol: str,
        gene_data: dict,
        output_path: Path,
    ) -> None:
        """Generate gene report.

        Args:
            gene_symbol: Gene symbol
            gene_data: Dict with all gene data from processor
            output_path: Output file path
        """
        logger.info(f"Generating gene report for {gene_symbol}")

        # get LLM descriptions
        if self._config.enable_llm_queries:
            gene_function, gene_expression = await asyncio.gather(
                self._llm.get_gene_function(gene_symbol),
                self._llm.get_gene_expression(gene_symbol),
            )
        else:
            gene_function = "TBA"
            gene_expression = "TBA"

        # generate tables
        gene_based_table = generate_markdown_table(gene_data["gene_based"], "gene_based")
        exome_results_table = generate_markdown_table(gene_data["exome"], "exome_results")
        gene_disease_table = generate_markdown_table(gene_data["gene_disease"], "gene_disease")
        pqtl_associations_table = generate_markdown_table(
            gene_data["qtl_associations"], "pqtl_associations"
        )

        # split expression by resource
        expression_by_resource = {}
        if gene_data["expression"] is not None and "resource" in gene_data["expression"].columns:
            for resource in gene_data["expression"]["resource"].unique().to_list():
                resource_expr = gene_data["expression"].filter(
                    gene_data["expression"]["resource"] == resource
                )
                expression_by_resource[resource] = generate_markdown_table(
                    resource_expr, "expression"
                )
        else:
            expression_by_resource["Unknown"] = "*No data available*\n"

        # pQTL analysis: analyze genes with coding variants as pQTLs if enough distinct genes
        pqtl_analysis = None
        pqtl_genes = _extract_pqtl_genes(gene_data["qtl_associations"])
        if len(pqtl_genes) >= self._config.min_pqtl_genes_for_analysis:
            if self._config.enable_llm_queries:
                genes_str = ", ".join(pqtl_genes)
                pqtl_analysis = await self._llm.analyze_pqtl_genes(genes_str)
            else:
                pqtl_analysis = "TBA"

        # render template
        template = self._jinja_env.get_template("gene.jinja2")
        content = template.render(
            gene_symbol=gene_symbol,
            generation_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            gene_function=gene_function,
            gene_expression=gene_expression,
            gene_based_table=gene_based_table,
            exome_results_table=exome_results_table,
            gene_disease_table=gene_disease_table,
            expression_by_resource=expression_by_resource,
            pqtl_associations_table=pqtl_associations_table,
            pqtl_analysis=pqtl_analysis,
        )

        # write output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(output_path, "w") as f:
            await f.write(content)

        logger.info(f"Gene report written to {output_path}")
