"""Main CLI entry point for genetics document generation."""

import argparse
import asyncio
import sys
from pathlib import Path

# handle both module and script execution
if __name__ == "__main__" and __package__ is None:
    # running as script, add parent to path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.clients.grapi_client import GRAPIClient
    from src.clients.llm_client import LLMClient
    from src.config import Config
    from src.generators.gene_report import GeneReportGenerator
    from src.generators.phenotype_report import PhenotypeReportGenerator
    from src.processing.gene_processor import GeneProcessor
    from src.processing.phenotype_processor import PhenotypeProcessor
    from src.utils.logging import get_logger, setup_logging
else:
    # running as module
    from .clients.grapi_client import GRAPIClient
    from .clients.llm_client import LLMClient
    from .config import Config
    from .generators.gene_report import GeneReportGenerator
    from .generators.phenotype_report import PhenotypeReportGenerator
    from .processing.gene_processor import GeneProcessor
    from .processing.phenotype_processor import PhenotypeProcessor
    from .utils.logging import get_logger, setup_logging


async def generate_phenotype_report(
    config: Config,
    resource: str,
    phenotype_code: str,
    template_path: Path,
    external_cs_file: Path | None = None,
    output_path: Path | None = None,
) -> None:
    """Generate phenotype report.

    Args:
        config: Application configuration
        resource: Resource name (e.g., 'finngen')
        phenotype_code: Phenotype code
        template_path: Path to the Jinja2 template file
        external_cs_file: Optional external credible sets file
        output_path: Optional output file path (default: {output_dir}/{phenotype_code}_report.md)
    """
    logger = get_logger()
    logger.info(f"Starting phenotype report generation for {resource}/{phenotype_code}")

    # initialize clients
    grapi_client = GRAPIClient(config)
    llm_client = LLMClient(config)

    # process phenotype data
    processor = PhenotypeProcessor(config, grapi_client)
    associations, scores_by_association = await processor.process_phenotype(
        resource, phenotype_code, external_cs_file
    )

    if not associations:
        logger.warning("No associations found, report generation skipped")
        return

    # generate report
    generator = PhenotypeReportGenerator(config, llm_client, template_path)
    if output_path is None:
        output_path = config.output_dir / f"{phenotype_code}_report.md"
    await generator.generate_report(
        resource,
        phenotype_code,
        associations,
        scores_by_association,
        grapi_client,
        output_path,
    )

    logger.info(f"Phenotype report generation complete: {output_path}")


async def generate_gene_report(config: Config, gene_symbol: str) -> None:
    """Generate gene report.

    Args:
        config: Application configuration
        gene_symbol: Gene symbol
    """
    logger = get_logger()
    logger.info(f"Starting gene report generation for {gene_symbol}")

    # initialize clients
    grapi_client = GRAPIClient(config)
    llm_client = LLMClient(config)

    # process gene data
    processor = GeneProcessor(config, grapi_client)
    gene_data = await processor.process_gene(gene_symbol)

    # generate report
    generator = GeneReportGenerator(config, llm_client)
    output_path = config.output_dir / f"{gene_symbol}_report.md"
    await generator.generate_report(gene_symbol, gene_data, output_path)

    logger.info(f"Gene report generation complete: {output_path}")


def main() -> int:
    """Main entry point.

    Returns:
        Exit code
    """
    parser = argparse.ArgumentParser(
        description="Generate documents from human genetics results"
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Path to .env configuration file (default: .env in current directory)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # phenotype command
    phenotype_parser = subparsers.add_parser(
        "phenotype", help="Generate phenotype report"
    )
    phenotype_parser.add_argument(
        "--resource", required=True, help="Resource name (e.g., finngen)"
    )
    phenotype_parser.add_argument("--phenotype", required=True, help="Phenotype code")
    phenotype_parser.add_argument(
        "--template",
        type=Path,
        required=True,
        help="Path to Jinja2 template file for report generation",
    )
    phenotype_parser.add_argument(
        "--external-cs-file",
        type=Path,
        help="Optional external credible sets TSV file",
    )
    phenotype_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: {output_dir}/{phenotype_code}_report.md)",
    )

    # gene command
    gene_parser = subparsers.add_parser("gene", help="Generate gene report")
    gene_parser.add_argument("--gene", required=True, help="Gene symbol")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    try:
        # load configuration
        config = Config.from_env(str(args.env_file) if args.env_file else None)
        config.ensure_directories()

        # setup logging
        setup_logging(config.log_level, config.log_dir)
        logger = get_logger()
        logger.info("Application started")
        logger.info(f"Command: {args.command}")

        # execute command
        if args.command == "phenotype":
            asyncio.run(
                generate_phenotype_report(
                    config,
                    args.resource,
                    args.phenotype,
                    args.template,
                    args.external_cs_file,
                    args.output,
                )
            )
        elif args.command == "gene":
            asyncio.run(generate_gene_report(config, args.gene))

        logger.info("Application finished successfully")
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 130
    except Exception as e:
        logger = get_logger()
        logger.error(f"Fatal error: {e}", exc_info=True)
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
