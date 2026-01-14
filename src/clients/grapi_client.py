"""Client for genetics results API (grAPI)."""

import asyncio
import json
from io import StringIO

import aiohttp
import polars as pl

from src.processing.evidence_scorer import CODING_CONSEQUENCES

from ..config import Config
from ..utils.cache import DiskCache
from ..utils.logging import get_logger

logger = get_logger()


class GRAPIClient:
    """Asynchronous client for genetics results API."""

    def __init__(self, config: Config):
        """Initialize grAPI client.

        Args:
            config: Application configuration
        """
        self._base_url = config.grapi_base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=config.grapi_timeout_seconds)
        self._max_retries = config.grapi_max_retries
        self._semaphore = asyncio.Semaphore(config.grapi_max_concurrent)
        self._min_mlog10p_exome = config.min_mlog10p_exome
        self._min_mlog10p_gene_based = config.min_mlog10p_gene_based
        self._cache = DiskCache(
            config.cache_dir / "grapi",
            read_enabled=config.cache_grapi_read,
            write_enabled=config.cache_grapi_write,
        )

    async def _make_request(self, session: aiohttp.ClientSession, endpoint: str) -> str | None:
        """Make HTTP request to grAPI with retries.

        Args:
            session: aiohttp session
            endpoint: API endpoint (without base URL)

        Returns:
            TSV response as string, or None if 404

        Raises:
            Exception: If request fails after all retries
        """
        url = f"{self._base_url}/{endpoint}"

        for attempt in range(self._max_retries):
            try:
                async with session.get(url, timeout=self._timeout) as response:
                    if response.status == 404:
                        logger.warning(f"grAPI returned 404 for {endpoint}")
                        return None

                    response.raise_for_status()
                    result = await response.text()
                    logger.debug(
                        f"grAPI request successful: {endpoint} "
                        f"(status={response.status}, attempt={attempt + 1}, size={len(result)} bytes)"
                    )
                    return result

            except asyncio.TimeoutError:
                logger.warning(f"grAPI timeout for {endpoint} (attempt {attempt + 1})")
                if attempt == self._max_retries - 1:
                    raise
                await asyncio.sleep(2**attempt)

            except aiohttp.ClientError as e:
                logger.warning(f"grAPI error for {endpoint}: {e} (attempt {attempt + 1})")
                if attempt == self._max_retries - 1:
                    raise
                await asyncio.sleep(2**attempt)

        raise Exception(f"Failed to fetch {endpoint} after {self._max_retries} retries")

    async def _fetch_with_cache(self, session: aiohttp.ClientSession, endpoint: str) -> str | None:
        """Fetch data with caching support.

        Args:
            session: aiohttp session
            endpoint: API endpoint

        Returns:
            TSV response as string or None if 404
        """
        # check cache first
        cached = await self._cache.get(endpoint, {})
        if cached is not None:
            return cached

        # fetch from API
        async with self._semaphore:
            result = await self._make_request(session, endpoint)

        # cache result (including None for 404s)
        await self._cache.set(endpoint, {}, result)
        return result

    async def get_credible_sets_by_phenotype(
        self, session: aiohttp.ClientSession, resource: str, phenotype_code: str
    ) -> pl.DataFrame | None:
        """Get credible sets for a phenotype.

        Args:
            session: aiohttp session
            resource: Resource name (e.g., 'finngen')
            phenotype_code: Phenotype code

        Returns:
            DataFrame with credible set data, or None if not found
        """
        endpoint = f"api/v1/credible_sets_by_phenotype/{resource}/{phenotype_code}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        # parse TSV into polars DataFrame
        df = pl.read_csv(StringIO(result), separator="\t", infer_schema_length=None)
        # TNRC18, TNFRSF9:
        # df = df.filter(
        #     pl.col("cs_id").is_in(["chr7:2513803-8217494_1", "chr1:6535440-9535440_1"])
        # )
        logger.debug(f"Retrieved {len(df)} credible set variants for {phenotype_code}")
        return df

    async def get_genes_in_region(
        self, session: aiohttp.ClientSession, chr: str, left: int, right: int
    ) -> pl.DataFrame | None:
        """Get genes in a genomic region.

        Args:
            session: aiohttp session
            chr: Chromosome
            left: Left boundary (bp)
            right: Right boundary (bp)

        Returns:
            DataFrame with gene data, or None if not found
        """
        endpoint = f"api/v1/genes_in_region/{chr}/{left}/{right}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(StringIO(result), separator="\t", infer_schema_length=None)
        logger.debug(f"Retrieved {len(df)} genes in region {chr}:{left}-{right}")
        return df

    async def get_colocalization_by_credible_set(
        self,
        session: aiohttp.ClientSession,
        resource: str,
        phenotype_code: str,
        cs_id: str,
    ) -> pl.DataFrame | None:
        """Get colocalization data for a credible set.

        Args:
            session: aiohttp session
            resource: Resource name (e.g., 'finngen')
            phenotype_code: Phenotype code
            cs_id: Credible set ID

        Returns:
            DataFrame with colocalization data, or None if not found
        """
        endpoint = f"api/v1/colocalization_by_credible_set_id/{resource}/{phenotype_code}/{cs_id}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(
            StringIO(result),
            separator="\t",
            infer_schema_length=None,
            schema_overrides={
                "trait": pl.Utf8,
                "trait_original": pl.Utf8,
            },
        )

        logger.debug(f"Retrieved {len(df)} colocalization results for credible set {cs_id}")
        return df

    async def get_colocalization_by_variant(
        self,
        session: aiohttp.ClientSession,
        resource: str,
        phenotype_code: str,
        variant: str,
    ) -> pl.DataFrame | None:
        """Get colocalization data for a variant.

        Args:
            session: aiohttp session
            resource: Resource name (e.g., 'finngen')
            phenotype_code: Phenotype code
            variant: Variant ID (chr:pos:ref:alt format)

        Returns:
            DataFrame with colocalization data, or None if not found
        """
        endpoint = f"api/v1/colocalization_by_variant/{variant}/{resource}/{phenotype_code}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(
            StringIO(result),
            separator="\t",
            infer_schema_length=None,
            schema_overrides={
                "trait1": pl.Utf8,
                "trait1_original": pl.Utf8,
                "trait2": pl.Utf8,
                "trait2_original": pl.Utf8,
            },
        )
        logger.debug(f"Retrieved {len(df)} colocalization results for variant {variant}")
        return df

    async def get_credible_sets_by_variant(
        self,
        session: aiohttp.ClientSession,
        variant: str,
    ) -> pl.DataFrame | None:
        """Get credible sets for a variant (for phenotypes not colocalized).

        Args:
            session: aiohttp session
            variant: Variant ID (chr:pos:ref:alt format)

        Returns:
            DataFrame with credible set data, or None if not found
        """
        endpoint = f"api/v1/credible_sets_by_variant/{variant}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(StringIO(result), separator="\t", infer_schema_length=None)
        logger.debug(f"Retrieved {len(df)} credible sets for variant {variant}")
        return df

    async def get_peak_to_genes(
        self, session: aiohttp.ClientSession, peak_id: str
    ) -> pl.DataFrame | None:
        """Get peak-to-gene links for a chromatin peak.

        Args:
            session: aiohttp session
            peak_id: Peak ID

        Returns:
            DataFrame with peak-to-gene data, or None if not found
        """
        endpoint = f"api/v1/peak_to_genes/{peak_id}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(
            StringIO(result),
            separator="\t",
            infer_schema_length=None,
            schema_overrides={
                "hurdle_aic": pl.Utf8,
                "hurdle_bic": pl.Utf8,
            },  # there are Inf values
        )
        logger.debug(f"Retrieved {len(df)} peak-to-gene links for peak {peak_id}")
        return df

    async def get_gene_based_results(
        self, session: aiohttp.ClientSession, gene: str
    ) -> pl.DataFrame | None:
        """Get gene-based association results.

        Args:
            session: aiohttp session
            gene: Gene symbol

        Returns:
            DataFrame with gene-based results, or None if not found
        """
        endpoint = f"api/v1/gene_based/{gene}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(
            StringIO(result),
            separator="\t",
            null_values=["NA"],
            infer_schema_length=None,
        ).filter(pl.col("annotation") != "synonymous")
        if self._min_mlog10p_gene_based > 0 and "mlog10p" in df.columns:
            df = df.filter(pl.col("mlog10p").cast(pl.Float64) >= self._min_mlog10p_gene_based)
        logger.debug(f"Retrieved {len(df)} gene-based results for {gene}")
        return df

    async def get_exome_results_by_gene(
        self, session: aiohttp.ClientSession, gene: str
    ) -> pl.DataFrame | None:
        """Get exome association results for a gene.

        Args:
            session: aiohttp session
            gene: Gene symbol

        Returns:
            DataFrame with exome results, or None if not found
        """
        endpoint = f"api/v1/exome_results_by_gene/{gene}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = (
            pl.read_csv(
                StringIO(result),
                separator="\t",
                null_values=["NA"],
                infer_schema_length=None,
            )
            .with_columns(
                pl.concat_str(
                    pl.col("chr"),
                    pl.col("pos"),
                    pl.col("ref"),
                    pl.col("alt"),
                    separator=":",
                ).alias("variant")
            )
            .filter(pl.col("annotation") != "synonymous")
        )
        if self._min_mlog10p_exome > 0 and "mlog10p" in df.columns:
            df = df.filter(pl.col("mlog10p").cast(pl.Float64) >= self._min_mlog10p_exome)
        logger.debug(f"Retrieved {len(df)} exome results for {gene}")
        return df

    async def get_gene_disease(
        self, session: aiohttp.ClientSession, gene: str
    ) -> pl.DataFrame | None:
        """Get Mendelian gene-disease associations.

        Args:
            session: aiohttp session
            gene: Gene symbol

        Returns:
            DataFrame with gene-disease data, or None if not found
        """
        endpoint = f"api/v1/gene_disease/{gene}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(StringIO(result), separator="\t", infer_schema_length=None)
        logger.debug(f"Retrieved {len(df)} gene-disease associations for {gene}")
        return df

    async def get_expression_by_gene(
        self, session: aiohttp.ClientSession, gene: str
    ) -> pl.DataFrame | None:
        """Get gene expression data.

        Args:
            session: aiohttp session
            gene: Gene symbol

        Returns:
            DataFrame with expression data, or None if not found
        """
        endpoint = f"api/v1/expression_by_gene/{gene}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = pl.read_csv(StringIO(result), separator="\t", infer_schema_length=None)
        logger.debug(f"Retrieved {len(df)} expression records for {gene}")
        return df

    async def get_credible_sets_by_pqtl_gene(
        self, session: aiohttp.ClientSession, gene: str
    ) -> pl.DataFrame | None:
        """Get associations where a gene is a QTL gene.

        Args:
            session: aiohttp session
            gene: Gene symbol

        Returns:
            DataFrame with QTL associations, or None if not found
        """
        endpoint = f"api/v1/credible_sets_by_qtl_gene/{gene}"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return None

        df = (
            pl.read_csv(StringIO(result), separator="\t", infer_schema_length=None)
            .filter(pl.col("data_type") == "pQTL")
            .filter(pl.col("most_severe").is_in(CODING_CONSEQUENCES))
        )
        logger.debug(f"Retrieved {len(df)} QTL associations for {gene}")
        return df

    async def get_trait_name_mapping(self, session: aiohttp.ClientSession) -> dict[str, str]:
        """Get mapping of phenotype codes to names.

        Args:
            session: aiohttp session

        Returns:
            Dict mapping phenotype codes to human-readable names
        """
        endpoint = "api/v1/trait_name_mapping"
        result = await self._fetch_with_cache(session, endpoint)

        if result is None:
            return {}

        mapping = json.loads(result)
        logger.debug(f"Retrieved {len(mapping)} trait name mappings")
        return mapping
