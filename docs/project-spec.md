# genetics-document-generation - Project specification

## Introduction

genetics-document-generation is an application that allows generation of documents of human genetics results and knowledge. Documents can be generated for genes and disease and other phenotypes, and they can be read by humans or LLM solutions. The information in the documents comes from a genetics results API and LLM prompt responses. The API-based data consists of GWAS, ExWAS and gene-based association results, eQTL (expression quantitative trait locus), pQTL (protein QTL), caQTL (chromatin accessibility QTL) and sQTL (splicing QTL) results, chromatin peak to gene data, gene and protein expression data and Mendelian gene-to-disease data.

## Purpose and Goals

- Create a Python program that generates a human and machine (LLM) readable markdown document given a gene of phenotype
- Provide options for flexibility and ease of both development and production use
- Keep the code structure clean and modular as requirements and available data types are subject to change

## Key Features

- The basic input of a program call is a phenotype or gene, for which a report will be generated
- The program calls a genetics results API (hereafter grAPI) to get result, annotation and other data
- The program calls an LLM (initially Claude but configurable) API to get responses to templated prompts that are generated based on data from grAPI
- When the input is a phenotype, the user can provide an additional text file of results that will be added to the report and/or used in its generation
- Parallel execution of grAPI and LLM queries with a configurable number of simultaneous queries
- Optional caching of grAPI and LLM results on disk with separate read/write controls
- Markdown rendering of resulting documents
- Separate document templates for phenotype and gene documents, with possibly other types of documents to be included in the future
- LLM prompt templates
- Docker container for easy deployment and execution

## Technical implementation considerations

- polars (`read_csv` or `scan_csv`) should be used to read and process data from grAPI
- polars DataFrame is the basic representation of data from grAPI, not dicts or anything else
- Parallelism and asynchronous code execution should be done with async/await using asyncio and aiofiles libraries, utilizing available processor cores
- When any error (failed API call, runtime error) happens, execution should be terminated IMMEDIATELY with stacktrace
- Exception to this error handling are 404 responses from grAPI which should be warning-level logged without terminating execution

## Phenotype documents

### Data-to-information logic

When the input is a phenotype, we use grAPI to get data on genetic associations to the phenotype. These associations are the basis of the document. Using additional data from grAPI, we determine evidence for different genes to be relevant in each association.

#### Step 1: Get association-to-gene pairs

First, query grAPI for associations (credible sets) for the given resource (e.g. finngen) and phenotype: `/api/v1/credible_sets_by_phenotype/{resource}/{phenotype_code}`

If the user gives an external credible set file, combine those with grAPI result. The external credible set file is tab-separated and has one variant per row. It has to contain at least these columns:

```
cs_id (credible set id)
chr
pos
ref
alt
pip (posterior inclusion probability)
af (allele frequency)
gene_most_severe (gene pertaining to VEP consequence)
most_severe (VEP consequence)
mlog10p (-log10(p-value))
beta
```

The external credible set file can also contain a `tier` column determining that the gene on that row should be considered that tier (1,2 or 3) regardless of the automatic tier definition done in step 3.

Then, for each credible set, the *left boundary* is defined as the minimum chromosome position of variants in the credible set, minus a configured padding. The left boundary is zero if it would be negative otherwise. The *right boundary* is defined as the maximum chromosome position of variants in the credible set, plus a configured padding.

Then, query grAPI for genes in the region defined by the left and right boundary: `/api/v1/genes_in_region/{chr}/{left}/{right}`

This results in *association-gene* pairs. Each association can be linked to zero or more genes.

#### Step 2: Get evidence for each association-gene pair

The purpose of this step is to gather evidence indicating how likely it is for each gene to be relevant for each association.

First, we query grAPI to get the data we will use for determining the evidence. There are three configurable data sources:

1. **Colocalization by credible set**: Query grAPI for colocalized associations based on credible set id: `/api/v1/colocalization_by_credible_set_id/{resource}/{phenotype_code}/{credible_set_id}`. Filter the returned data by H4 (`PP.H4.abf`) above a configurable threshold, e.g. 0.8.

2. **Colocalization by variant**: Query grAPI for colocalized associations based on the lead variant (variant with highest PIP): `/api/v1/colocalization_by_variant/{variant}/{resource}/{phenotype_code}`. Filter by H4. Both this and the credible set query are needed because of differences in underlying resource versions on which colocalization computation has been done.

3. **Credible sets by variant** (for non-colocalized phenotypes): Query grAPI for credible sets based on the lead variant: `/api/v1/credible_sets_by_variant/{variant}`. This endpoint returns data in a different format than the colocalization endpoints - the `beta` and `mlog10p` columns are renamed to `hit_beta` and `hit_mlog10p`, and missing columns (`PP.H4.abf`, `cs_overlap`) are filled with "NA". This source is useful when generating reports for phenotypes that have not been colocalized.

Each source can be independently enabled/disabled via configuration flags. By default, the first two are enabled and the third is disabled.

The returned data from enabled sources are merged - augment the data from the first enabled source with data from subsequent sources when they return `trait`-`cell_type` pairs not seen in earlier responses.

This results in a list of colocalized GWAS/eQTL/pQTL/caQTL/sQTL associations.

Based on those colocalized associations, for each gene from step 1 for this credible set, determine whether that gene has eQTL/pQTL/sQTL evidence separately (gene is in the `trait` column in the returned colocalization data, and `data_type` tells the type of QTL).

For caQTLs in the colocalized association data, the `trait` column in the returned colocalization data corresponds to a chromatin peak id, and `cell_type` corresponds to the cell type in which that peak is open. For each peak, query grAPI for peak-to-gene links: `api/v1/peak_to_genes/{peak_id}`. Filter the returned data to the cell types from the colocalized association data to get to a list of genes supported by caQTL evidence with a peak-to-gene link in certain cell types.

#### Step 3: Score each association-gene pair

Each gene is assigned to a tier and given a score using V2G (variant-to-gene) routing.

##### Tier Assignment

There are three tiers:

**Tier 1:** There is a coding variant (`most_severe` is one of "missense_variant", "frameshift_variant", "inframe_insertion", "inframe_deletion", "transcript_ablation", "stop_gained", "stop_lost", "start_lost", "splice_acceptor_variant", "splice_donor_variant", "incomplete_terminal_codon_variant", "protein_altering_variant", "coding_sequence_variant") in the gene in the credible set with a PIP > 0.05 (configurable)

**Tier 2:** There is eQTL/pQTL/caQTL evidence for the gene from step 2

**Tier 3:** The gene is not tier 1 or tier 2

In each association, each gene can and has to be included in exactly one of the tiers.

##### V2G (Variant-to-Gene) Scoring

The V2G scoring system routes GWAS signal through genes based on functional evidence using per-variant weights and enrichment factors.

**Step 1: Per-variant weight calculation**
```
w_ij = prior_i × Π_k (1 + (λ_k - 1) × e_ijk)
```

Where:
- `prior_i`: Gene-level prior probability (uniform 1/N or distance-based decay to nearest gene boundary)
- `λ_k`: Enrichment factor for evidence type k (configurable)
- `e_ijk`: Evidence strength (0-1) linking variant j to gene i via mechanism k

**Step 2: Routing probability**
```
P(gene_i | variant_j) = w_ij / Σ_g w_gj
```

**Step 3: Gene posterior (marginalize over variants)**
```
P(gene_i | Data) = 0.95 × Σ_j PIP_j × P(gene_i | variant_j) / Σ_g Σ_j PIP_j × P(gene_g | variant_j)
```

The posteriors are scaled to sum to 0.95 per credible set, reflecting a 95% probability that the causal gene is among the considered genes.

**Evidence types and default enrichment factors:**
- `coding_lof` (λ=35.0): Loss-of-function variants (frameshift, stop_gained, stop_lost, start_lost, splice_acceptor, splice_donor, transcript_ablation)
- `coding_missense` (λ=12.0): Missense and protein-altering variants
- `eqtl` (λ=8.0): Expression QTL evidence
- `sqtl` (λ=6.0): Splicing QTL evidence
- `caqtl` (λ=4.0): Chromatin accessibility QTL evidence
- `pqtl` (λ=15.0): Protein QTL evidence

**Configuration options:**
- `V2G_PRIOR_MODE`: "uniform" or "distance" (default: uniform)
- `V2G_EVIDENCE_MODE`: "binary" (0/1) or "continuous" (H4/PIP values) (default: binary)
- `V2G_DISTANCE_DECAY_RATE`: Decay rate for distance-based prior (default: 5e-6)
- `V2G_ENRICHMENT_*`: Enrichment factors for each evidence type (configurable)

### Trait name mapping

The report uses the `api/v1/trait_name_mapping` endpoint to resolve phenotype codes to human-readable names. This mapping is applied to:
1. The main report heading (phenotype display name)
2. The trait column in GWAS colocalization tables

The endpoint returns a JSON object mapping phenotype codes to names: `{code: name, ...}`. If a code is not found in the mapping, the code itself is used as fallback.

### Output document structure

When the input is a phenotype, the output document can either be just one markdown file, or one markdown file per genetic association plus a gene summary markdown file. This is configurable.

#### Gene summary table

The phenotype output markdown first contains a gene summary table. Each row in the table is an association-gene pair. The columns of the table are:
```
Credible set ID (risk/protective)
Gene
Score
TIER1
TIER2
TIER3
CASCADE
FinnGen eQTL
FinnGen caQTL
FinnGen pQTL
UKBB pQTL
Other eQTL
Other sQTL
Other pQTL
Nearest
Distance (bp)
```

`Score` is the V2G posterior probability computed using variant-to-gene routing with evidence-specific enrichment factors.

Each cell of the table has `X` if the gene has that column's evidence in the association. CASCADE means that the gene has both FinnGen eQTL and FinnGen caQTL (including peak-to-gene in the same cell type) evidence.

FinnGen data can be identified by the `resource` field being `finngen` in the API responses. Similarly, UKBB is `ukbb`.

`Distance (bp)` is not an `X` indicator but the base pair distance to either the start or end (whichever is closer) of the gene from the lead variant (highest PIP) in the association. If the lead variant overlaps a gene, the distance is zero. `Nearest` indicates whether the gene is the nearest gene to the lead variant. There can be multiple "nearest" genes for an association when multiple genes overlap the lead variant.

#### Section for each association

After the gene summary table, there is a section for each association that shows the data from grAPI as well as responses to LLM prompts describing the association and genes in it.

The section header is of the format *Association 1: chr1:1000-1000000 (non-coding, protective/risk, N genes)*. An association is considered *coding* if there is a coding variant in the credible set with configurable PIP > 0.05 (so there is at least one tier 1 gene). Otherwise an association is considered *non-coding*. An association is considered *protective* if the lead variant has beta < 0 and af < 0.5 or beta > 0 and af > 0.5. Otherwise, the the association is considered *risk*. The number of genes is the number of genes in the association region determined in step 1 above.

Include all tables and subsections in this section even if there is no data for them. When there is no data, indicate that.

The section includes the following information pertaining directly to the association itself:

- Table of variants and their statistics in this association (credible set)
- Table of colocalized cis-eQTL associations
- Table of colocalized cis-pQTL associations
- Table of colocalized cis-sQTL associations
- Table of colocalized cis-caQTL associations, including peak-to-gene links if any

*cis* associations are associations where TSS (transcription start site) of a gene (start of gene if the gene is on the plus strand and end of gene if the gene is on the minus strand) is located a maximum number of base pairs from the lead variant. Include a configuration variable defining this cis distance.

Table columns are configurable via `TABLE_COLUMNS` in `src/generators/markdown_builder.py`, allowing selection and renaming of columns for each table type.

The section also includes the following information pertaining indirectly to the association:

- Table of colocalized GWAS associations (deduplicated)
- LLM prompt analysis of the colocalized GWAS associations (triggered when the number of distinct phenotypes meets or exceeds the configurable threshold)
- Table of colocalized trans-pQTL associations (pQTLs that are not cis)

The section also includes, pertaining to each gene in the association:

- Tier of the gene (1, 2 or 3)
- Categories of evidence for the gene: eQTL, pQTL etc. using tables for each kind of evidence
- Gene function string from LLM prompt response
- Gene expression string from LLM prompt response
- Table of gene-based association results (`/api/v1/gene_based/{gene}`), filtered by configurable mlog10p threshold and excluding synonymous variants
- Table of exome association results (`/api/v1/exome_results_by_gene/{gene}`), filtered by configurable mlog10p threshold (default p < 1e-6) and excluding synonymous variants
- Table of Mendelian gene-disease associations (`/api/v1/gene_disease/{gene}`)
- Tables of gene expression data (`/api/v1/expression_by_gene`) split by `resource`
- Table of associations where this gene is a pQTL gene in cis or trans (include a column for cis/trans) (`/api/v1/credible_sets_by_qtl_gene/{gene}`)
- LLM prompt analysis of the genes that contain a coding variant that is a pQTL for this gene (triggered when the number of distinct genes in the `gene_most_severe` column, excluding "NA" values, meets or exceeds the configurable threshold)

## Gene documents

### Output document structure

Include all tables and subsections in this section even if there is no data for them. When there is no data, indicate that.

- Gene function string from LLM prompt response
- Gene expression string from LLM prompt response
- Table of gene-based association results (`/api/v1/gene_based/{gene}`), filtered by configurable mlog10p threshold
- Table of exome association results (`/api/v1/exome_results_by_gene/{gene}`), filtered by configurable mlog10p threshold (default p < 1e-6) and excluding synonymous variants
- Table of Mendelian gene-disease associations (`/api/v1/gene_disease/{gene}`)
- Tables of gene expression data (`/api/v1/expression_by_gene`) split by `resource`
- Table of associations where this gene is a pQTL gene in cis or trans (include a column for cis/trans) (`/api/v1/credible_sets_by_qtl_gene/{gene}`)
- LLM prompt analysis of the genes that contain a coding variant that is a pQTL for this gene (triggered when the number of distinct genes in the `gene_most_severe` column, excluding "NA" values, meets or exceeds the configurable threshold)

## Document and prompt templates

Output documents and LLM prompts should be templated at `src/templates`. It should be possible to remove sections and move them around in the output document templates freely. It should be possible to add sections with minimal coding as new data types become available.

## Configuration

All configuration is given in a `.env` file and this repository should contain an example `.env.example` file.

The configuration includes:

- Which LLM API to use (Claude etc.)
- LLM model ID (e.g. claude-sonnet-4-5-20250929)
- Anthropic API key (in the future possibly another service)
- grAPI base URL
- whether to make LLM queries or just use a placeholder text
- number of concurrent grAPI calls, timeout in seconds, and number of retries
- number of concurrent LLM API calls, timeout in seconds, and number of retries
- output directory
- whether to create one big markdown report for a phenotype or per-association markdown files
- separate read/write cache controls for grAPI and LLM results
- V2G prior mode (uniform or distance-based)
- V2G evidence mode (binary or continuous)
- V2G enrichment factors for each evidence type
- V2G distance decay rate for distance-based prior
- padding in base pairs for association left and right boundary computation
- minimum PIP for a variant to be considered coding
- distance defining which QTLs are cis
- minimum H4 (PP.H4.abf) for determining colocalization
- minimum mlog10p threshold for exome results filtering
- minimum mlog10p threshold for gene-based results filtering
- minimum number of distinct genes in pQTL table to trigger LLM analysis (default 3)
- minimum number of distinct phenotypes in GWAS colocalization table to trigger LLM analysis (default 2)
- boolean flags to enable/disable each colocalization data source:
  - colocalization_by_credible_set (default: true)
  - colocalization_by_variant (default: true)
  - credible_sets_by_variant for non-colocalized phenotypes (default: false)

## Logging

The application uses a structured logging approach with clearly defined log levels:

- **Warning Level**: Used when data are not found
  - grAPI returns 404 for a query
  - Other relevant situations

- **Information Level**: Used only for top-level operations
  - Program initialization and startup
  - Action completion (starting/finishing report generation)
  - Critical path operations
  - Summaries of performed operations (number of grAPI/LLM calls per report, number of associations or genes included in the report etc.)

- **Debug Level**: Used for implementation details and secondary operations
  - Function entry/exit logging
  - grAPI call details (URL, response code, number of rows returned)
  - LLM call details (URL, response code, length of response)
  - Cache hit/miss details
  - Data processing details
  - File operations details

Log files can be found in the application's log directory:
  - Default location: `logs/` relative to the application's output directory
  - File naming pattern: `{date}.log`

Do not include API keys, credentials or other sensitive information in the logs or any other output.

## Testing

The codebase includes compherensive end-to-end tests. Testing makes sure that:

- For a test phenotype and a few test genes, reports are generated successfully (data for test phenotype is given from a text file instead of grAPI)
- The generated markdown is properly structured and valid
- The generated documents meet certain content criteria, e.g. for a given test phenotype, the document has to contain info on at least N genetic associations and at least M genes
- Defined sections of the generated documents contain data in a defined way (e.g. a populated table or text)

## Documentation

- Keep this document updated with architectural decisions and implementation
- Keep README.md updated with instructions on how to use the program

## Implementation Status

### Completed Components

#### Core Infrastructure
- **Configuration Management** (`src/config.py`): Environment variable-based configuration with validation and type checking
- **Logging** (`src/utils/logging.py`): Structured logging with file and console handlers, proper log levels
- **Caching** (`src/utils/cache.py`): Hash-based disk caching for API and LLM responses with async support and separate read/write controls

#### Data Models
- **Gene Model** (`src/models/gene.py`): Gene representation with TSS calculation and distance methods
- **Association Model** (`src/models/association.py`): Credible set representation with coding status, risk type, colocalization data, and peak-to-gene link storage
- **Evidence Model** (`src/models/evidence.py`): Gene tiers, evidence tracking, and culprit probability scores

#### API Clients
- **grAPI Client** (`src/clients/grapi_client.py`): Async HTTP client with retry logic, caching, configurable result filtering (mlog10p thresholds for exome/gene-based results), and all required endpoints including `credible_sets_by_variant` for non-colocalized phenotypes
- **LLM Client** (`src/clients/llm_client.py`): Anthropic Claude integration with template-based prompts and caching (placeholder responses not cached when LLM disabled)

#### Data Processing Pipeline
- **Phenotype Processor** (`src/processing/phenotype_processor.py`): Implements 3-step pipeline for phenotype reports
  - Step 1: Association-gene pair determination with boundary calculation
  - Step 2: Evidence gathering via colocalization queries and peak-to-gene linking with cell-type filtering
  - Step 3: Gene tier assignment and probability scoring with proper caQTL evidence detection
- **Gene Processor** (`src/processing/gene_processor.py`): Fetches all required gene data in parallel
- **Evidence Scorer** (`src/processing/evidence_scorer.py`): Tier assignment logic, probability calculations, and caQTL evidence via peak-to-gene links
- **Colocalization Processor** (`src/processing/colocalization.py`): H4 filtering, data normalization for credible_sets_by_variant endpoint, multi-source merging (up to 3 sources with deduplication), cis/trans splitting, and data type categorization

#### Report Generation
- **Markdown Builder** (`src/generators/markdown_builder.py`): GitHub-flavored markdown table generation with proper escaping, automatic mlog10p to p-value conversion, configurable column selection/renaming via `TABLE_COLUMNS`, and enhanced caQTL tables with peak-to-gene links
- **Phenotype Report Generator** (`src/generators/phenotype_report.py`): Jinja2-based phenotype document generation with colocalization table population (cis/trans filtering, data type splitting, and peak-to-gene enrichment for caQTLs)
- **Gene Report Generator** (`src/generators/gene_report.py`): Jinja2-based gene document generation
- **Document Templates** (`src/templates/documents/`):
  - `phenotype.jinja2`: Main phenotype report structure
  - `phenotype_association.jinja2`: Per-association section
  - `phenotype_gene_summary.jinja2`: Gene summary only report
  - `gene.jinja2`: Gene report structure
  - `gene_section.jinja2`: Gene section within phenotype reports

#### CLI and Entry Point
- **Main CLI** (`src/main.py`): Command-line interface with argparse for phenotype and gene commands
  - Phenotype command requires `--template` argument specifying the Jinja2 template file path

#### Testing
- Basic test structure with pytest
- Configuration tests (`tests/test_config.py`)
- Gene model tests (`tests/test_gene.py`): Tests for TSS calculation and distance methods
- Markdown builder tests (`tests/test_markdown_builder.py`)
- Evidence scorer tests (`tests/test_evidence_scorer.py`): Tests for tier assignment and probability calculations
- Colocalization processor tests (`tests/test_colocalization.py`): Tests for data normalization, multi-source merging, H4 filtering, and config flags

#### Docker
- **Dockerfile**: Multi-stage build based on Python 3.10-slim with optimized layer caching
- **.dockerignore**: Excludes development files, caches, and unnecessary artifacts from build context

#### Documentation
- **README.md**: Complete usage instructions, installation guide, Docker usage, configuration reference
- **.env.example**: All configuration parameters documented
- **pyproject.toml**: Project metadata and development dependencies

### Architecture Decisions

1. **Hybrid Templating**: Jinja2 for document structure, Python functions for complex table generation
   - Rationale: Flexibility for structure changes while maintaining full control over table formatting

2. **Async/Await Throughout**: All I/O operations use async patterns
   - Rationale: Maximize throughput for parallel API calls

3. **Polars for Data**: All grAPI responses converted to polars DataFrames
   - Rationale: Efficient data manipulation and consistent API

4. **Hash-Based Caching**: Cache keys derived from endpoint and parameters
   - Rationale: Simple, reliable, and works across restarts

5. **Modular Processing**: Separate processors for phenotype and gene workflows
   - Rationale: Clear separation of concerns, easier testing and maintenance

6. **Automatic P-value Conversion**: Tables with mlog10p columns automatically convert to p-value representation
   - Rationale: More readable reports with p-values in standard scientific notation

7. **Configurable Table Columns**: All table types have configurable column selection and renaming via `TABLE_COLUMNS`
   - Rationale: Flexibility to customize report output without code changes

8. **Separate Cache Read/Write Controls**: Independent enable/disable for reading and writing cache
   - Rationale: Support workflows like read-only cache usage or fresh data collection

### To Be Implemented

1. Add per-association file output mode
2. Create comprehensive test suite with test data
3. Optimize cache storage (compression, TTL, size limits)
