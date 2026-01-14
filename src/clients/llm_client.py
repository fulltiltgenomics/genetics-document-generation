"""Client for LLM API (Claude)."""

import asyncio
from pathlib import Path

import aiofiles
from anthropic import AsyncAnthropic

from ..config import Config
from ..utils.cache import DiskCache
from ..utils.logging import get_logger

logger = get_logger()


class LLMClient:
    """Asynchronous client for LLM API."""

    def __init__(self, config: Config):
        """Initialize LLM client.

        Args:
            config: Application configuration
        """
        self._config = config
        self._enabled = config.enable_llm_queries
        self._semaphore = asyncio.Semaphore(config.llm_max_concurrent)
        self._cache = DiskCache(
            config.cache_dir / "llm",
            read_enabled=config.cache_llm_read,
            write_enabled=config.cache_llm_write,
        )
        self._client = None
        if config.llm_api == "anthropic" and config.anthropic_api_key:
            self._client = AsyncAnthropic(api_key=config.anthropic_api_key)

        # load prompt templates
        self._template_dir = Path(__file__).parent.parent / "templates" / "prompts"
        self._template_cache: dict[str, str] = {}
        self._template_lock = asyncio.Lock()

    async def _load_template(self, template_name: str) -> str:
        """Load prompt template from file (cached after first load).

        Args:
            template_name: Name of template file (without .txt extension)

        Returns:
            Template content as string
        """
        if template_name in self._template_cache:
            return self._template_cache[template_name]

        # slow path: acquire lock to prevent concurrent file opens
        async with self._template_lock:
            # double-check after acquiring lock
            if template_name in self._template_cache:
                return self._template_cache[template_name]

            template_path = self._template_dir / f"{template_name}.txt"
            async with aiofiles.open(template_path) as f:
                content = await f.read()

            self._template_cache[template_name] = content
            return content

    async def _make_request(self, prompt: str) -> str:
        """Make LLM API request with retries.

        Args:
            prompt: Prompt to send to LLM

        Returns:
            LLM response text

        Raises:
            Exception: If request fails after all retries
        """
        if not self._client:
            raise ValueError("LLM client not properly configured")

        for attempt in range(self._config.llm_max_retries):
            try:
                url = "https://api.anthropic.com/v1/messages"
                logger.debug(f"LLM request URL: {url}")
                response = await self._client.messages.create(
                    model=self._config.llm_model,
                    max_tokens=2048,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = response.content[0].text
                logger.debug(f"LLM request successful (attempt={attempt + 1}, length={len(text)})")
                return text

            except Exception as e:
                logger.warning(f"LLM error: {e} (attempt {attempt + 1})")
                if attempt == self._config.llm_max_retries - 1:
                    raise
                await asyncio.sleep(2**attempt)

        raise Exception(f"Failed to get LLM response after {self._config.llm_max_retries} retries")

    async def query_with_template(self, template_name: str, variables: dict[str, str]) -> str:
        """Query LLM using a template with variable substitution.

        Args:
            template_name: Name of template file (without .txt extension)
            variables: Variables to substitute in template

        Returns:
            LLM response text
        """
        # load template
        template = await self._load_template(template_name)

        # substitute variables
        prompt = template
        for key, value in variables.items():
            prompt = prompt.replace(f"{{{key}}}", value)

        # check cache first
        cache_key = f"{template_name}_{variables}"
        cached = await self._cache.get("llm_query", {"prompt": cache_key})
        if cached is not None:
            logger.debug(f"LLM cache hit for template {template_name}")
            return cached

        # return placeholder without caching if LLM is disabled
        if not self._enabled:
            return "[LLM queries disabled]"

        # make request
        async with self._semaphore:
            response = await self._make_request(prompt)

        # only cache real LLM responses
        await self._cache.set("llm_query", {"prompt": cache_key}, response)
        return response

    async def get_gene_function(self, gene_symbol: str) -> str:
        """Get gene function description from LLM.

        Args:
            gene_symbol: Gene symbol

        Returns:
            Gene function description
        """
        return await self.query_with_template(
            "gene_function",
            {"gene_symbol": gene_symbol},
        )

    async def get_gene_expression(self, gene_symbol: str) -> str:
        """Get gene expression description from LLM.

        Args:
            gene_symbol: Gene symbol

        Returns:
            Gene expression description
        """
        return await self.query_with_template(
            "gene_expression",
            {"gene_symbol": gene_symbol},
        )

    async def analyze_colocalized_phenotypes(self, phenotypes: str) -> str:
        """Analyze colocalized phenotypes.

        Args:
            phenotypes: Formatted list of colocalized phenotypes

        Returns:
            Analysis of phenotypes
        """
        return await self.query_with_template(
            "colocalized_phenotypes_analysis",
            {"phenotypes": phenotypes},
        )

    async def analyze_pqtl_genes(self, genes: str) -> str:
        """Analyze genes with coding variants that are pQTLs.

        Args:
            genes: Formatted list of genes

        Returns:
            Analysis of pQTL genes
        """
        return await self.query_with_template(
            "pqtl_genes_analysis",
            {"genes": genes},
        )

    async def summarize_related_phenotypes(self, gene_symbol: str, phenotypes: str) -> str:
        """Summarize phenotypes related to a gene.

        Args:
            gene_symbol: Gene symbol
            phenotypes: Formatted list of phenotypes

        Returns:
            Summary of related phenotypes
        """
        return await self.query_with_template(
            "related_phenotypes_summary",
            {"gene_symbol": gene_symbol, "phenotypes": phenotypes},
        )
