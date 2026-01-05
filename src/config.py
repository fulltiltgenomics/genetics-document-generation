"""Configuration management for genetics document generation."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class Config:
    """Application configuration loaded from environment variables."""

    # LLM configuration
    llm_api: str
    llm_model: str
    anthropic_api_key: str
    enable_llm_queries: bool

    # grAPI configuration
    grapi_base_url: str
    grapi_max_concurrent: int
    grapi_timeout_seconds: int
    grapi_max_retries: int

    # LLM API configuration
    llm_max_concurrent: int
    llm_timeout_seconds: int
    llm_max_retries: int

    # Output configuration
    output_dir: Path
    output_split_by_association: bool

    # Caching configuration
    cache_grapi_read: bool
    cache_grapi_write: bool
    cache_llm_read: bool
    cache_llm_write: bool
    cache_dir: Path

    # V2G (variant-to-gene) scoring parameters
    v2g_prior_mode: str  # "uniform" or "distance"
    v2g_evidence_mode: str  # "binary" or "continuous"
    v2g_distance_decay_rate: float
    v2g_enrichment_coding_lof: float
    v2g_enrichment_coding_missense: float
    v2g_enrichment_eqtl: float
    v2g_enrichment_sqtl: float
    v2g_enrichment_caqtl: float
    v2g_enrichment_pqtl: float

    # Association boundary parameters
    association_boundary_padding: int

    # Variant and evidence thresholds
    min_pip_coding: float
    cis_distance_bp: int
    min_h4_colocalization: float
    min_mlog10p_exome: float
    min_mlog10p_gene_based: float
    min_pqtl_genes_for_analysis: int
    min_coloc_phenotypes_for_analysis: int

    # Colocalization data source configuration
    coloc_source_by_credible_set: bool
    coloc_source_by_variant: bool
    coloc_source_credible_sets_by_variant: bool

    # Logging configuration
    log_level: str
    log_dir: Path

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "Config":
        """Load configuration from environment variables.

        Args:
            env_file: Optional path to .env file. If None, looks for .env in current directory.

        Returns:
            Config instance with values loaded from environment.

        Raises:
            ValueError: If required environment variables are missing or invalid.
        """
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        def get_env(key: str, required: bool = True, default: str | None = None) -> str:
            value = os.getenv(key, default)
            if required and value is None:
                raise ValueError(f"Required environment variable {key} is not set")
            return value or ""

        def get_bool(key: str, default: str = "false") -> bool:
            return get_env(key, required=False, default=default).lower() in (
                "true",
                "1",
                "yes",
            )

        def get_int(key: str, default: str) -> int:
            return int(get_env(key, required=False, default=default))

        def get_float(key: str, default: str) -> float:
            return float(get_env(key, required=False, default=default))

        return cls(
            llm_api=get_env("LLM_API", default="anthropic"),
            llm_model=get_env("LLM_MODEL", required=False, default="claude-sonnet-4-5-20250929"),
            anthropic_api_key=get_env("ANTHROPIC_API_KEY"),
            enable_llm_queries=get_bool("ENABLE_LLM_QUERIES", "true"),
            grapi_base_url=get_env("GRAPI_BASE_URL"),
            grapi_max_concurrent=get_int("GRAPI_MAX_CONCURRENT", "10"),
            grapi_timeout_seconds=get_int("GRAPI_TIMEOUT_SECONDS", "30"),
            grapi_max_retries=get_int("GRAPI_MAX_RETRIES", "3"),
            llm_max_concurrent=get_int("LLM_MAX_CONCURRENT", "5"),
            llm_timeout_seconds=get_int("LLM_TIMEOUT_SECONDS", "60"),
            llm_max_retries=get_int("LLM_MAX_RETRIES", "3"),
            output_dir=Path(get_env("OUTPUT_DIR", required=False, default="output")),
            output_split_by_association=get_bool("OUTPUT_SPLIT_BY_ASSOCIATION", "false"),
            cache_grapi_read=get_bool("CACHE_GRAPI_READ", "true"),
            cache_grapi_write=get_bool("CACHE_GRAPI_WRITE", "true"),
            cache_llm_read=get_bool("CACHE_LLM_READ", "true"),
            cache_llm_write=get_bool("CACHE_LLM_WRITE", "true"),
            cache_dir=Path(get_env("CACHE_DIR", required=False, default="cache")),
            v2g_prior_mode=get_env("V2G_PRIOR_MODE", required=False, default="uniform"),
            v2g_evidence_mode=get_env("V2G_EVIDENCE_MODE", required=False, default="binary"),
            v2g_distance_decay_rate=get_float("V2G_DISTANCE_DECAY_RATE", "5e-6"),
            v2g_enrichment_coding_lof=get_float("V2G_ENRICHMENT_CODING_LOF", "35.0"),
            v2g_enrichment_coding_missense=get_float("V2G_ENRICHMENT_CODING_MISSENSE", "12.0"),
            v2g_enrichment_eqtl=get_float("V2G_ENRICHMENT_EQTL", "8.0"),
            v2g_enrichment_sqtl=get_float("V2G_ENRICHMENT_SQTL", "6.0"),
            v2g_enrichment_caqtl=get_float("V2G_ENRICHMENT_CAQTL", "4.0"),
            v2g_enrichment_pqtl=get_float("V2G_ENRICHMENT_PQTL", "15.0"),
            association_boundary_padding=get_int("ASSOCIATION_BOUNDARY_PADDING", "50000"),
            min_pip_coding=get_float("MIN_PIP_CODING", "0.05"),
            cis_distance_bp=get_int("CIS_DISTANCE_BP", "1000000"),
            min_h4_colocalization=get_float("MIN_H4_COLOCALIZATION", "0.8"),
            min_mlog10p_exome=get_float("MIN_MLOG10P_EXOME", "6.0"),
            min_mlog10p_gene_based=get_float("MIN_MLOG10P_GENE_BASED", "0.0"),
            min_pqtl_genes_for_analysis=get_int("MIN_PQTL_GENES_FOR_ANALYSIS", "3"),
            min_coloc_phenotypes_for_analysis=get_int("MIN_COLOC_PHENOTYPES_FOR_ANALYSIS", "2"),
            coloc_source_by_credible_set=get_bool("COLOC_SOURCE_BY_CREDIBLE_SET", "true"),
            coloc_source_by_variant=get_bool("COLOC_SOURCE_BY_VARIANT", "true"),
            coloc_source_credible_sets_by_variant=get_bool(
                "COLOC_SOURCE_CREDIBLE_SETS_BY_VARIANT", "false"
            ),
            log_level=get_env("LOG_LEVEL", required=False, default="INFO"),
            log_dir=Path(get_env("LOG_DIR", required=False, default="logs")),
        )

    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
