"""Phenotype report generator."""

import asyncio
from datetime import datetime
from pathlib import Path

import aiofiles
import polars as pl
from jinja2 import Environment, FileSystemLoader

from ..clients.llm_client import LLMClient
from ..config import Config
from ..models.association import Association
from ..models.evidence import AssociationGeneScores
from ..processing.colocalization import ColocalizationProcessor
from ..utils.logging import get_logger
from .markdown_builder import (
    _parse_cs_id_sort_key,
    generate_caqtl_table_with_genes,
    generate_colocalization_table,
    generate_gene_summary_table,
    generate_markdown_table,
    generate_variants_table,
)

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


def _extract_coloc_phenotypes(gwas_df: pl.DataFrame | None) -> list[str]:
    """Extract unique phenotype names from GWAS colocalization data.

    Args:
        gwas_df: DataFrame with GWAS colocalization data containing trait column

    Returns:
        List of unique phenotype names, excluding NA values
    """
    if gwas_df is None or len(gwas_df) == 0:
        return []

    if "trait" not in gwas_df.columns:
        return []

    phenotypes = (
        gwas_df.select("trait")
        .unique()
        .filter(pl.col("trait") != "NA")
        .filter(pl.col("trait").is_not_null())
        .to_series()
        .to_list()
    )

    return sorted(phenotypes)


def _apply_trait_mapping(
    df: pl.DataFrame | None, trait_name_mapping: dict[str, str]
) -> pl.DataFrame | None:
    """Apply trait name mapping to a DataFrame's trait column.

    Args:
        df: DataFrame that may contain a trait column
        trait_name_mapping: Mapping of phenotype codes to names

    Returns:
        DataFrame with mapped trait names, or original if no trait column
    """
    if df is None or len(df) == 0:
        return df
    if "trait" not in df.columns:
        return df
    return df.with_columns(
        pl.col("trait").replace(trait_name_mapping, default=pl.col("trait"))
    )


class PhenotypeReportGenerator:
    """Generates phenotype documents from processed data."""

    def __init__(self, config: Config, llm_client: LLMClient, template_path: Path):
        """Initialize phenotype report generator.

        Args:
            config: Application configuration
            llm_client: LLM client instance
            template_path: Path to main phenotype template file
        """
        self._config = config
        self._llm = llm_client
        self._coloc_processor = ColocalizationProcessor(config)
        self._template_path = template_path

        # setup Jinja2 environment with template's directory as base
        self._jinja_env = Environment(
            loader=FileSystemLoader(str(template_path.parent.resolve()))
        )

    async def _generate_association_section(
        self,
        idx: int,
        association: Association,
        scores: AssociationGeneScores,
        grapi_client,
        session,
        trait_name_mapping: dict[str, str],
    ) -> str:
        """Generate markdown section for an association.

        Args:
            idx: Association index (1-based)
            association: Association object
            scores: Gene scores for this association
            grapi_client: grAPI client for fetching gene data
            session: aiohttp session
            trait_name_mapping: Mapping of phenotype codes to names

        Returns:
            Markdown content for the association section
        """
        logger.debug(f"Generating association section {idx} ({association.cs_id})")

        # prepare tables
        variants_table = generate_variants_table(association.variants)

        # get colocalization data from association
        coloc_df = association.colocalization_data

        # build genes_by_symbol for cis/trans filtering
        genes_by_symbol = {
            gene.gene_symbol: (gene.start, gene.end, gene.strand)
            for gene in association.genes
        }

        # split into cis and trans
        cis_df, trans_df = self._coloc_processor.filter_cis(
            coloc_df, association.lead_variant_pos, genes_by_symbol
        )

        # split cis data by type
        cis_by_type = self._coloc_processor.split_by_data_type(cis_df)

        # generate colocalization tables
        cis_eqtl_table = generate_colocalization_table(cis_by_type.get("eQTL"), "eQTL")
        cis_pqtl_table = generate_colocalization_table(cis_by_type.get("pQTL"), "pQTL")
        cis_sqtl_table = generate_colocalization_table(cis_by_type.get("sQTL"), "sQTL")
        cis_caqtl_table = generate_caqtl_table_with_genes(
            cis_by_type.get("caQTL"), association.peak_to_gene_data
        )
        # apply trait name mapping to GWAS data and remove duplicates
        gwas_df = _apply_trait_mapping(cis_by_type.get("GWAS"), trait_name_mapping)
        if gwas_df is not None and len(gwas_df) > 0:
            gwas_df = gwas_df.unique()
        gwas_coloc_table = generate_colocalization_table(gwas_df, "GWAS")

        # filter trans data for pQTLs only
        trans_pqtl_df = None
        if trans_df is not None and "data_type" in trans_df.columns:
            trans_pqtl_df = trans_df.filter(trans_df["data_type"] == "pQTL")
            if len(trans_pqtl_df) == 0:
                trans_pqtl_df = None

        trans_pqtl_table = generate_colocalization_table(trans_pqtl_df, "pQTL")

        # LLM analysis of colocalized phenotypes if enough distinct phenotypes
        coloc_phenotype_analysis = None
        coloc_phenotypes = _extract_coloc_phenotypes(gwas_df)
        if len(coloc_phenotypes) >= self._config.min_coloc_phenotypes_for_analysis:
            if self._config.enable_llm_queries:
                phenotypes_str = ", ".join(coloc_phenotypes)
                coloc_phenotype_analysis = await self._llm.analyze_colocalized_phenotypes(phenotypes_str)
            else:
                coloc_phenotype_analysis = "TBA"

        # generate gene sections
        gene_sections = []
        for gene_symbol, evidence in scores.gene_evidence.items():
            gene_section = await self._generate_gene_section(
                gene_symbol, evidence, grapi_client, session, trait_name_mapping
            )
            gene_sections.append(gene_section)

        # render template
        region_length = association.right_boundary - association.left_boundary
        region_length_kb = f"{region_length / 1000:.1f}"

        template = self._jinja_env.get_template("phenotype_association.jinja2")
        content = template.render(
            idx=idx,
            cs_id=association.cs_id,
            region_length_kb=region_length_kb,
            coding_status=association.coding_status,
            risk_type=association.risk_type,
            n_genes=len(scores.gene_evidence),
            variants_table=variants_table,
            cis_eqtl_table=cis_eqtl_table,
            cis_pqtl_table=cis_pqtl_table,
            cis_sqtl_table=cis_sqtl_table,
            cis_caqtl_table=cis_caqtl_table,
            gwas_coloc_table=gwas_coloc_table,
            trans_pqtl_table=trans_pqtl_table,
            coloc_phenotype_analysis=coloc_phenotype_analysis,
            genes=gene_sections,
        )

        return content

    async def _generate_gene_section(
        self,
        gene_symbol: str,
        evidence,
        grapi_client,
        session,
        trait_name_mapping: dict[str, str],
    ) -> str:
        """Generate markdown section for a gene within an association.

        Args:
            gene_symbol: Gene symbol
            evidence: Gene evidence object
            grapi_client: grAPI client
            session: aiohttp session
            trait_name_mapping: Mapping of phenotype codes to names

        Returns:
            Markdown content for the gene section
        """
        logger.debug(f"Generating gene section for {gene_symbol}")

        # create evidence summary
        evidence_items = []
        if evidence.has_coding_variant:
            evidence_items.append("Coding variant (Tier 1)")
        if evidence.has_eqtl:
            evidence_items.append("eQTL evidence")
        if evidence.has_pqtl:
            evidence_items.append("pQTL evidence")
        if evidence.has_sqtl:
            evidence_items.append("sQTL evidence")
        if evidence.has_caqtl:
            evidence_items.append("caQTL evidence")
        if evidence.has_cascade:
            evidence_items.append("CASCADE (eQTL + caQTL)")
        if evidence.is_nearest:
            evidence_items.append(f"Nearest gene (distance: {evidence.distance_bp} bp)")

        evidence_summary = (
            "- " + "\n- ".join(evidence_items)
            if evidence_items
            else "*No specific evidence*"
        )

        # fetch gene data
        if self._config.enable_llm_queries:
            gene_function, gene_expression = await asyncio.gather(
                self._llm.get_gene_function(gene_symbol),
                self._llm.get_gene_expression(gene_symbol),
            )
        else:
            gene_function = "TBA"
            gene_expression = "TBA"

        # fetch additional gene data
        gene_based, exome, gene_disease, expression, pqtl_assocs = await asyncio.gather(
            grapi_client.get_gene_based_results(session, gene_symbol),
            grapi_client.get_exome_results_by_gene(session, gene_symbol),
            grapi_client.get_gene_disease(session, gene_symbol),
            grapi_client.get_expression_by_gene(session, gene_symbol),
            grapi_client.get_credible_sets_by_pqtl_gene(session, gene_symbol),
        )

        # apply trait name mapping and generate tables
        gene_based = _apply_trait_mapping(gene_based, trait_name_mapping)
        exome = _apply_trait_mapping(exome, trait_name_mapping)
        pqtl_assocs = _apply_trait_mapping(pqtl_assocs, trait_name_mapping)

        gene_based_table = generate_markdown_table(gene_based, "gene_based")
        exome_results_table = generate_markdown_table(exome, "exome_results")
        gene_disease_table = generate_markdown_table(gene_disease, "gene_disease")
        pqtl_associations_table = generate_markdown_table(
            pqtl_assocs, "pqtl_associations"
        )

        # split expression by resource
        expression_tables = {}
        if expression is not None and "resource" in expression.columns:
            for resource in expression["resource"].unique().to_list():
                resource_expr = expression.filter(expression["resource"] == resource)
                expression_tables[resource] = generate_markdown_table(
                    resource_expr, "expression"
                )

        # pQTL analysis: analyze genes with coding variants as pQTLs if enough distinct genes
        pqtl_analysis = None
        pqtl_genes = _extract_pqtl_genes(pqtl_assocs)
        if len(pqtl_genes) >= self._config.min_pqtl_genes_for_analysis:
            if self._config.enable_llm_queries:
                genes_str = ", ".join(pqtl_genes)
                pqtl_analysis = await self._llm.analyze_pqtl_genes(genes_str)
            else:
                pqtl_analysis = "TBA"

        # render gene section template
        template = self._jinja_env.get_template("gene_section.jinja2")
        content = template.render(
            gene_symbol=gene_symbol,
            tier=evidence.tier.value,
            probability=f"{evidence.score:.4f}",
            evidence_summary=evidence_summary,
            gene_function=gene_function,
            gene_expression=gene_expression,
            gene_based_table=gene_based_table if gene_based is not None else None,
            exome_results_table=exome_results_table if exome is not None else None,
            gene_disease_table=gene_disease_table if gene_disease is not None else None,
            expression_tables=expression_tables if expression_tables else None,
            pqtl_associations_table=(
                pqtl_associations_table if pqtl_assocs is not None else None
            ),
            pqtl_analysis=pqtl_analysis,
        )

        return content

    async def generate_report(
        self,
        resource: str,
        phenotype_name: str,
        associations: list[Association],
        scores_by_association: dict[str, AssociationGeneScores],
        grapi_client,
        output_path: Path,
    ) -> None:
        """Generate phenotype report.

        Args:
            resource: Resource name
            phenotype_name: Phenotype name/code
            associations: List of associations
            scores_by_association: Gene scores by association ID
            grapi_client: grAPI client for fetching additional data
            output_path: Output file path
        """
        logger.info(f"Generating phenotype report for {resource}/{phenotype_name}")

        # generate gene summary table
        gene_summary_table = generate_gene_summary_table(
            associations, scores_by_association
        )

        # generate association sections
        import aiohttp

        async with aiohttp.ClientSession() as session:
            # fetch trait name mapping
            trait_name_mapping = await grapi_client.get_trait_name_mapping(session)

            # resolve phenotype display name
            phenotype_display_name = trait_name_mapping.get(
                phenotype_name, phenotype_name
            )

            # sort associations by chromosome, position, and set number
            sorted_associations = sorted(
                associations, key=lambda a: _parse_cs_id_sort_key(a.cs_id)
            )

            association_tasks = [
                self._generate_association_section(
                    idx + 1,
                    assoc,
                    scores_by_association[assoc.cs_id],
                    grapi_client,
                    session,
                    trait_name_mapping,
                )
                for idx, assoc in enumerate(sorted_associations)
            ]
            association_contents = await asyncio.gather(*association_tasks)

        # render main template
        template = self._jinja_env.get_template(self._template_path.name)
        content = template.render(
            resource=resource,
            phenotype_name=phenotype_display_name,
            phenotype_code=phenotype_name,
            generation_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            gene_summary_table=gene_summary_table,
            associations=association_contents,
        )

        # write output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(output_path, "w") as f:
            await f.write(content)
