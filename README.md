# genetics-document-generation

Generate human and machine-readable documents from human genetics results.

## Overview

This application generates comprehensive markdown documents for genes and phenotypes using data from a genetics results API (grAPI) and LLM (Claude). Documents include genetic associations, colocalization evidence, gene functions, expression patterns, and more.

See [docs/project-spec.md](docs/project-spec.md) for project spefication and data presentation logic.

## Features

- **Phenotype Reports**: Detailed reports on genetic associations for phenotypes
  - A detailed section for each credible set (CS) for the phenotype
  - Per-CS gene tier assignments and culprit probabilities
  - Colocalization evidence (eQTL, pQTL, sQTL, caQTL, GWAS)
  - LLM-generated analyses and summaries

- **Gene Reports**: Comprehensive reports for individual genes
  - Gene function and expression patterns
  - Gene-based and exome association results
  - Mendelian gene-disease associations
  - QTL associations

- **Flexible Configuration**
  - Templated reports and LLM prompts
  - Plenty of parameters configurable via environment variables
  - Support for external credible set files
  - Read/write caching settings for API calls and LLM calls separately

## Installation

### Requirements

- Python 3.13 or higher

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd genetics-document-generation
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Copy the example environment file and configure:
```bash
cp .env.example .env
# Edit .env with your API keys and settings
```

## Configuration

All configuration is managed through environment variables in a `.env` file. See `.env.example` for all available options.

### Required Configuration

```bash
# API Configuration
ANTHROPIC_API_KEY=your_api_key_here
GRAPI_BASE_URL=https://your-grapi-instance.com
```

## Usage

### Generate Phenotype Report

```bash
python3 -m src.main phenotype \
  --resource finngen \
  --phenotype T2D \
  --template src/templates/documents/phenotype.jinja2
```

Generate a gene summary only report:
```bash
python3 -m src.main phenotype \
  --resource finngen \
  --phenotype T2D \
  --template src/templates/documents/phenotype_gene_summary.jinja2
```

With external credible sets file:
```bash
python3 -m src.main phenotype \
  --resource finngen \
  --phenotype T2D \
  --template src/templates/documents/phenotype.jinja2 \
  --external-cs-file data/external_credible_sets.tsv
```

### Generate Gene Report

```bash
python3 -m src.main gene --gene APOE
```

### Custom Configuration File

```bash
python3 -m src.main --env-file /path/to/custom.env phenotype --resource finngen --phenotype T2D
```

## Docker

### Building the Image

```bash
docker build -t genetics-doc-gen .
```

### Running with Docker

Basic usage with environment variables:
```bash
docker run --rm \
  -e ANTHROPIC_API_KEY=your_key \
  -e GRAPI_BASE_URL=https://your-api.com \
  -v $(pwd)/output:/app/output \
  genetics-doc-gen phenotype \
    --resource finngen \
    --phenotype T2D \
    --template src/templates/documents/phenotype.jinja2
```

Using an env file:
```bash
docker run --rm \
  --env-file .env \
  -v $(pwd)/output:/app/output \
  genetics-doc-gen phenotype \
    --resource finngen \
    --phenotype T2D \
    --template src/templates/documents/phenotype.jinja2
```

With persistent cache:
```bash
docker run --rm \
  --env-file .env \
  -v $(pwd)/output:/app/output \
  -v $(pwd)/cache:/app/cache \
  -v $(pwd)/logs:/app/logs \
  genetics-doc-gen gene --gene APOE
```

Generate a gene report:
```bash
docker run --rm \
  --env-file .env \
  -v $(pwd)/output:/app/output \
  genetics-doc-gen gene --gene BRCA1
```

### Docker Volumes

The container uses the following directories that can be mounted as volumes:

| Container Path | Purpose |
|---------------|---------|
| `/app/output` | Generated report files |
| `/app/cache` | Cached API responses |
| `/app/logs` | Application logs |

## External Credible Sets File Format

External credible sets should be tab-separated with the following required columns:

```
cs_id            Credible set ID
chr              Chromosome
pos              Position
ref              Reference allele
alt              Alternative allele
pip              Posterior inclusion probability
af               Allele frequency
gene_most_severe Gene from VEP consequence
most_severe      VEP consequence
mlog10p          -log10(p-value)
beta             Effect size for the alternative allele
```

Optional column:
- `tier`: Override automatic tier assignment (1, 2, or 3)

## Output

Reports are generated as markdown files in the `output/` directory (configurable via `OUTPUT_DIR`):

- Phenotype reports: `{phenotype_code}_report.md`
- Gene reports: `{gene_symbol}_report.md`

## Development

### Running Tests

```bash
pytest tests/
```

### Code Quality

Format and lint code:
```bash
ruff check src/ tests/
ruff format src/ tests/
```

Type checking:
```bash
mypy src/
```

## Project Structure

```
genetics-document-generation/
├── src/
│   ├── clients/           # API clients (grAPI, LLM)
│   ├── models/            # Data models
│   ├── processing/        # Data processing pipeline
│   ├── generators/        # Report generators
│   ├── templates/         # Jinja2 and prompt templates
│   ├── utils/             # Utilities (cache, logging)
│   ├── config.py          # Configuration management
│   └── main.py            # CLI entry point
├── tests/                 # Test suite
├── docs/                  # Documentation
├── .env.example           # Example configuration
├── pyproject.toml         # Project metadata
├── requirements.txt       # Dependencies
├── Dockerfile             # Docker build instructions
├── .dockerignore          # Docker build exclusions
├── LICENSE                # MIT license
└── README.md              # This file
```

## Logging

Logs are written to the `logs/` directory (configurable via `LOG_DIR`):
- Console output: INFO level and above
- File output: Configured via `LOG_LEVEL` (default: INFO)
- Log files: `logs/YYYY-MM-DD.log`

## Caching

Cache files are stored in the `cache/` directory (configurable via `CACHE_DIR`):
- `cache/grapi/`: Cached grAPI responses
- `cache/llm/`: Cached LLM responses

Clear cache by deleting the cache directory.

## License

MIT

## Support

For issues and questions, please open an issue on GitHub.
