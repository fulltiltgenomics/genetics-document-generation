"""Gene document data processing."""

import asyncio

import aiohttp
import polars as pl

from ..clients.grapi_client import GRAPIClient
from ..config import Config
from ..utils.logging import get_logger

logger = get_logger()


class GeneProcessor:
    """Processes gene data for gene documents."""

    def __init__(self, config: Config, grapi_client: GRAPIClient):
        """Initialize gene processor.

        Args:
            config: Application configuration
            grapi_client: grAPI client instance
        """
        self._config = config
        self._grapi = grapi_client

    async def process_gene(
        self, gene_symbol: str
    ) -> dict[str, pl.DataFrame | None]:
        """Process gene data.

        Args:
            gene_symbol: Gene symbol

        Returns:
            Dict with all gene data
        """
        logger.info(f"Processing gene: {gene_symbol}")

        async with aiohttp.ClientSession() as session:
            # fetch all gene data in parallel
            results = await asyncio.gather(
                self._grapi.get_gene_based_results(session, gene_symbol),
                self._grapi.get_exome_results_by_gene(session, gene_symbol),
                self._grapi.get_gene_disease(session, gene_symbol),
                self._grapi.get_expression_by_gene(session, gene_symbol),
                self._grapi.get_credible_sets_by_pqtl_gene(session, gene_symbol),
            )

            gene_data = {
                "gene_based": results[0],
                "exome": results[1],
                "gene_disease": results[2],
                "expression": results[3],
                "qtl_associations": results[4],
            }

            logger.info(f"Processing complete for {gene_symbol}")
            return gene_data
