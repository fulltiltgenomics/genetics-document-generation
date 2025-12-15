"""Phenotype document data processing pipeline."""

import asyncio
from pathlib import Path

import aiohttp
import polars as pl

from ..clients.grapi_client import GRAPIClient
from ..config import Config
from ..models.association import Association
from ..models.evidence import AssociationGeneScores
from ..models.gene import Gene
from ..utils.logging import get_logger
from .colocalization import ColocalizationProcessor
from .evidence_scorer import EvidenceScorer

logger = get_logger()


class PhenotypeProcessor:
    """Processes phenotype data through the 3-step pipeline."""

    def __init__(self, config: Config, grapi_client: GRAPIClient):
        """Initialize phenotype processor.

        Args:
            config: Application configuration
            grapi_client: grAPI client instance
        """
        self._config = config
        self._grapi = grapi_client
        self._coloc_processor = ColocalizationProcessor(config)
        self._evidence_scorer = EvidenceScorer(config)

    def _load_external_credible_sets(self, file_path: Path) -> pl.DataFrame | None:
        """Load external credible sets from TSV file.

        Args:
            file_path: Path to TSV file

        Returns:
            DataFrame with credible set data or None if file not found
        """
        if not file_path.exists():
            logger.warning(f"External credible sets file not found: {file_path}")
            return None

        try:
            df = pl.read_csv(file_path, separator="\t")
            logger.info(f"Loaded {len(df)} variants from external credible sets file")
            return df
        except Exception as e:
            logger.error(f"Error loading external credible sets file: {e}")
            raise

    async def _step1_get_association_gene_pairs(
        self,
        session: aiohttp.ClientSession,
        resource: str,
        phenotype_code: str,
        external_cs_file: Path | None = None,
    ) -> list[Association]:
        """Step 1: Get association-gene pairs.

        Args:
            session: aiohttp session
            resource: Resource name (e.g., 'finngen')
            phenotype_code: Phenotype code
            external_cs_file: Optional external credible sets file

        Returns:
            List of associations with genes
        """
        logger.info(f"Step 1: Getting association-gene pairs for {phenotype_code}")

        # get credible sets from grAPI
        cs_df = await self._grapi.get_credible_sets_by_phenotype(
            session, resource, phenotype_code
        )

        # load and merge external credible sets if provided
        if external_cs_file:
            external_df = self._load_external_credible_sets(external_cs_file)
            if external_df is not None:
                if cs_df is None:
                    cs_df = external_df
                else:
                    cs_df = pl.concat([cs_df, external_df])
                    logger.info(f"Merged credible sets: total {len(cs_df)} variants")

        if cs_df is None or len(cs_df) == 0:
            logger.warning(f"No credible sets found for {phenotype_code}")
            return []

        # group by credible set ID
        associations = []
        for cs_id in cs_df["cs_id"].unique().to_list():
            cs_variants = cs_df.filter(pl.col("cs_id") == cs_id)

            # calculate boundaries
            min_pos = cs_variants["pos"].min()
            max_pos = cs_variants["pos"].max()
            left = max(0, min_pos - self._config.association_boundary_padding)
            right = max_pos + self._config.association_boundary_padding

            # get lead variant (highest PIP)
            lead_idx = cs_variants["pip"].arg_max()
            lead_variant = cs_variants.row(lead_idx, named=True)

            # get chromosome
            chr = cs_variants["chr"][0]

            # get genes in region
            genes_df = await self._grapi.get_genes_in_region(session, chr, left, right)

            genes = []
            if genes_df is not None and len(genes_df) > 0:
                for gene_row in genes_df.iter_rows(named=True):
                    # API returns hgnc_symbol, gene_name, chrom, gene_start, gene_end, gene_strand
                    gene_symbol = gene_row.get("hgnc_symbol") or gene_row.get(
                        "gene_name", ""
                    )
                    if not gene_symbol or gene_symbol == "NA":
                        logger.debug(f"Skipping gene with empty/NA symbol in {cs_id}")
                        continue
                    gene = Gene(
                        gene_id=gene_row.get("gene_id", ""),
                        gene_symbol=gene_symbol,
                        chr=gene_row.get("chrom", chr),
                        start=gene_row.get("gene_start", 0),
                        end=gene_row.get("gene_end", 0),
                        strand=gene_row.get("gene_strand", "+"),
                    )
                    genes.append(gene)

            association = Association(
                cs_id=cs_id,
                chr=chr,
                variants=cs_variants,
                lead_variant_pos=lead_variant["pos"],
                lead_variant_beta=lead_variant["beta"],
                lead_variant_af=lead_variant["aaf"],
                left_boundary=left,
                right_boundary=right,
                genes=genes,
            )

            associations.append(association)
            logger.debug(
                f"Association {cs_id}: {chr}:{left}-{right}, "
                f"{len(cs_variants)} variants, {len(genes)} genes"
            )

        logger.info(f"Step 1 complete: {len(associations)} associations")
        return associations

    async def _step2_get_evidence(
        self,
        session: aiohttp.ClientSession,
        resource: str,
        phenotype_code: str,
        association: Association,
    ) -> pl.DataFrame | None:
        """Step 2: Get evidence for an association.

        Args:
            session: aiohttp session
            resource: Resource name (e.g., 'finngen')
            phenotype_code: Phenotype code
            association: Association to get evidence for

        Returns:
            DataFrame with merged colocalization data
        """
        coloc_by_cs = None
        coloc_by_variant = None
        cs_by_variant = None

        # build lead variant ID (needed for variant-based queries)
        lead_row = association.variants.filter(
            pl.col("pos") == association.lead_variant_pos
        ).row(0, named=True)
        lead_variant_id = (
            f"{association.chr}:{lead_row['pos']}:{lead_row['ref']}:{lead_row['alt']}"
        )

        # fetch from enabled sources in parallel
        fetch_tasks = []
        task_names = []

        if self._config.coloc_source_by_credible_set:
            fetch_tasks.append(
                self._grapi.get_colocalization_by_credible_set(
                    session, resource, phenotype_code, association.cs_id
                )
            )
            task_names.append("coloc_by_cs")

        if self._config.coloc_source_by_variant:
            fetch_tasks.append(
                self._grapi.get_colocalization_by_variant(
                    session, resource, phenotype_code, lead_variant_id
                )
            )
            task_names.append("coloc_by_variant")

        if self._config.coloc_source_credible_sets_by_variant:
            fetch_tasks.append(
                self._grapi.get_credible_sets_by_variant(session, lead_variant_id)
            )
            task_names.append("cs_by_variant")

        # execute all enabled fetches in parallel
        if fetch_tasks:
            results = await asyncio.gather(*fetch_tasks)
            result_map = dict(zip(task_names, results))

            # apply H4 filter to colocalization sources only
            if "coloc_by_cs" in result_map:
                coloc_by_cs = self._coloc_processor.filter_by_h4(
                    result_map["coloc_by_cs"]
                )

            if "coloc_by_variant" in result_map:
                coloc_by_variant = self._coloc_processor.filter_by_h4(
                    result_map["coloc_by_variant"]
                )

            if "cs_by_variant" in result_map:
                # normalize credible_sets_by_variant to match colocalization schema
                # no H4 filter since it doesn't have PP.H4.abf
                cs_by_variant = (
                    self._coloc_processor.normalize_credible_sets_by_variant(
                        result_map["cs_by_variant"]
                    )
                )

        # merge all sources
        merged_coloc = self._coloc_processor.merge_colocalization_data(
            coloc_by_cs, coloc_by_variant, cs_by_variant
        )

        # for caQTLs, fetch peak-to-gene links and filter by cell type
        peak_to_gene_data = None
        if merged_coloc is not None and len(merged_coloc) > 0:
            caqtl_data = merged_coloc.filter(pl.col("data_type") == "caQTL")
            if len(caqtl_data) > 0:
                # fetch peak-to-gene for each unique peak
                peak_ids = caqtl_data["trait"].unique().to_list()
                peak_tasks = [
                    self._grapi.get_peak_to_genes(session, peak_id)
                    for peak_id in peak_ids
                ]
                peak_results = await asyncio.gather(*peak_tasks)

                # combine all peak-to-gene results and filter by cell types in colocalization
                all_p2g = []
                for peak_id, p2g_df in zip(peak_ids, peak_results):
                    if p2g_df is not None and len(p2g_df) > 0:
                        # get cell types for this peak from colocalization data
                        peak_cell_types = (
                            caqtl_data.filter(pl.col("trait") == peak_id)["cell_type"]
                            .unique()
                            .to_list()
                        )
                        # filter peak-to-gene by these cell types
                        if "cell_type" in p2g_df.columns:
                            filtered_p2g = p2g_df.filter(
                                pl.col("cell_type").is_in(peak_cell_types)
                            )
                        else:
                            # no cell_type column, include all
                            filtered_p2g = p2g_df

                        if len(filtered_p2g) > 0:
                            # add peak_id column for joining later
                            filtered_p2g = filtered_p2g.with_columns(
                                pl.lit(peak_id).alias("peak_id")
                            )
                            all_p2g.append(filtered_p2g)

                if all_p2g:
                    peak_to_gene_data = pl.concat(all_p2g)
                    logger.debug(
                        f"Filtered peak-to-gene data: {len(peak_to_gene_data)} "
                        f"gene-peak-celltype links"
                    )

        return merged_coloc, peak_to_gene_data

    async def _step3_score_genes(
        self,
        association: Association,
        genes: list[Gene],
        colocalization_df: pl.DataFrame | None,
        peak_to_gene_df: pl.DataFrame | None,
        external_tiers: dict[str, int] | None = None,
    ) -> AssociationGeneScores:
        """Step 3: Score genes in an association.

        Args:
            association: Association to score
            genes: List of genes in the association
            colocalization_df: Colocalization data
            peak_to_gene_df: Peak-to-gene link data (filtered by cell type)
            external_tiers: External tier assignments

        Returns:
            Association gene scores
        """
        return self._evidence_scorer.score_association_genes(
            association_id=association.cs_id,
            genes=genes,
            lead_variant_pos=association.lead_variant_pos,
            variants_df=association.variants,
            colocalization_df=colocalization_df,
            peak_to_gene_df=peak_to_gene_df,
            external_tiers=external_tiers,
        )

    async def process_phenotype(
        self,
        resource: str,
        phenotype_code: str,
        external_cs_file: Path | None = None,
    ) -> tuple[list[Association], dict[str, AssociationGeneScores]]:
        """Process phenotype through full pipeline.

        Args:
            resource: Resource name (e.g., 'finngen')
            phenotype_code: Phenotype code
            external_cs_file: Optional external credible sets file

        Returns:
            Tuple of (associations, gene_scores_by_association)
        """
        logger.info(f"Processing phenotype: {resource}/{phenotype_code}")

        async with aiohttp.ClientSession() as session:
            # step 1: get association-gene pairs
            associations = await self._step1_get_association_gene_pairs(
                session, resource, phenotype_code, external_cs_file
            )

            if not associations:
                logger.warning(f"No associations found for {phenotype_code}")
                return [], {}

            # step 2 & 3: get evidence and score for each association
            logger.info(
                f"Step 2-3: Getting evidence and scoring {len(associations)} associations"
            )

            scores_by_association = {}
            for association in associations:
                # get evidence
                colocalization_df, peak_to_gene_df = await self._step2_get_evidence(
                    session, resource, phenotype_code, association
                )

                # store colocalization and peak-to-gene data in association for later use
                association.colocalization_data = colocalization_df
                association.peak_to_gene_data = peak_to_gene_df

                # use genes from association (already fetched in step 1)
                genes = association.genes

                # get external tiers if provided
                external_tiers = None
                if external_cs_file and "tier" in association.variants.columns:
                    tier_data = association.variants.filter(
                        pl.col("tier").is_not_null()
                    )
                    if len(tier_data) > 0:
                        external_tiers = dict(
                            zip(
                                tier_data["gene_most_severe"].to_list(),
                                tier_data["tier"].to_list(),
                            )
                        )

                # score genes
                scores = await self._step3_score_genes(
                    association,
                    genes,
                    colocalization_df,
                    peak_to_gene_df,
                    external_tiers,
                )
                scores_by_association[association.cs_id] = scores

            logger.info(f"Processing complete for {phenotype_code}")
            return associations, scores_by_association
