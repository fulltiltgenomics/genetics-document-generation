"""Colocalization data processing and filtering."""

import polars as pl

from ..config import Config
from ..utils.logging import get_logger

logger = get_logger()


class ColocalizationProcessor:
    """Processes and filters colocalization data."""

    def __init__(self, config: Config):
        """Initialize colocalization processor.

        Args:
            config: Application configuration
        """
        self._config = config

    def filter_by_h4(self, coloc_df: pl.DataFrame | None) -> pl.DataFrame | None:
        """Filter colocalization data by H4 threshold.

        Args:
            coloc_df: DataFrame with colocalization data

        Returns:
            Filtered DataFrame or None if no data
        """
        if coloc_df is None or len(coloc_df) == 0:
            return None

        if "PP.H4.abf" not in coloc_df.columns:
            logger.warning("Colocalization data missing PP.H4.abf column")
            return coloc_df

        filtered = coloc_df.filter(
            pl.col("PP.H4.abf") >= self._config.min_h4_colocalization
        )

        if len(filtered) == 0:
            return None

        logger.debug(
            f"Filtered colocalization data: {len(coloc_df)} -> {len(filtered)} "
            f"(H4 >= {self._config.min_h4_colocalization})"
        )

        return filtered

    def normalize_credible_sets_by_variant(
        self, cs_by_variant: pl.DataFrame | None
    ) -> pl.DataFrame | None:
        """Normalize credible_sets_by_variant data to match colocalization schema.

        Renames beta -> hit_beta, mlog10p -> hit_mlog10p and adds missing columns
        (PP.H4.abf, cs_overlap) with NA values.

        Args:
            cs_by_variant: DataFrame from credible_sets_by_variant endpoint

        Returns:
            Normalized DataFrame or None if no data
        """
        if cs_by_variant is None or len(cs_by_variant) == 0:
            return None

        # rename columns to match colocalization schema
        rename_map = {}
        if "beta" in cs_by_variant.columns:
            rename_map["beta"] = "hit_beta"
        if "mlog10p" in cs_by_variant.columns:
            rename_map["mlog10p"] = "hit_mlog10p"

        if rename_map:
            cs_by_variant = cs_by_variant.rename(rename_map)

        # add missing columns with NA values
        if "PP.H4.abf" not in cs_by_variant.columns:
            cs_by_variant = cs_by_variant.with_columns(pl.lit("NA").alias("PP.H4.abf"))
        if "cs_overlap" not in cs_by_variant.columns:
            cs_by_variant = cs_by_variant.with_columns(pl.lit("NA").alias("cs_overlap"))

        logger.debug(f"Normalized credible_sets_by_variant: {len(cs_by_variant)} rows")

        return cs_by_variant

    def merge_colocalization_data(
        self,
        coloc_by_cs: pl.DataFrame | None,
        coloc_by_variant: pl.DataFrame | None,
        cs_by_variant: pl.DataFrame | None = None,
    ) -> pl.DataFrame | None:
        """Merge colocalization data from all available sources.

        Augments credible set data with variant data when variant query returns
        trait-cell_type pairs not seen in credible set query. Also includes
        normalized credible_sets_by_variant data for non-colocalized phenotypes.

        Args:
            coloc_by_cs: Colocalization data by credible set
            coloc_by_variant: Colocalization data by variant
            cs_by_variant: Credible sets by variant (normalized)

        Returns:
            Merged DataFrame or None if no data
        """
        # collect all non-None dataframes
        dfs_to_merge = []

        if coloc_by_cs is not None and len(coloc_by_cs) > 0:
            dfs_to_merge.append(("coloc_by_cs", coloc_by_cs))

        if coloc_by_variant is not None and len(coloc_by_variant) > 0:
            dfs_to_merge.append(("coloc_by_variant", coloc_by_variant))

        if cs_by_variant is not None and len(cs_by_variant) > 0:
            dfs_to_merge.append(("cs_by_variant", cs_by_variant))

        if not dfs_to_merge:
            return None

        if len(dfs_to_merge) == 1:
            return dfs_to_merge[0][1]

        # start with the first source
        result = dfs_to_merge[0][1]

        # track seen trait-cell_type pairs for deduplication
        if "trait" not in result.columns or "cell_type" not in result.columns:
            logger.warning("Colocalization data missing trait or cell_type column")
            return result

        seen_pairs = set(
            zip(
                result["trait"].to_list(),
                result["cell_type"].to_list(),
            )
        )

        # merge remaining sources, adding only new trait-cell_type pairs
        for source_name, df in dfs_to_merge[1:]:
            if "trait" not in df.columns or "cell_type" not in df.columns:
                continue

            new_rows = []
            for row in df.iter_rows(named=True):
                pair = (row["trait"], row["cell_type"])
                if pair not in seen_pairs:
                    new_rows.append(row)
                    seen_pairs.add(pair)

            if new_rows:
                try:
                    new_df = pl.DataFrame(new_rows)
                    result = pl.concat([result, new_df], how="vertical_relaxed")
                    logger.debug(
                        f"Merged {source_name}: added {len(new_rows)} new rows"
                    )
                except pl.exceptions.SchemaError as e:
                    logger.warning(f"Schema error merging {source_name}: {e}")
                    continue

        logger.debug(f"Final merged colocalization data: {len(result)} rows")
        return result

    def filter_cis(
        self,
        coloc_df: pl.DataFrame | None,
        lead_variant_pos: int,
        genes_by_symbol: dict[str, tuple[int, int, str]],
    ) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
        """Filter colocalization data into cis and trans.

        cis associations are those where the TSS of the gene is within a configured
        distance from the lead variant.

        Args:
            coloc_df: DataFrame with colocalization data
            lead_variant_pos: Position of lead variant
            genes_by_symbol: Dict mapping gene symbols to (start, end, strand)

        Returns:
            Tuple of (cis_df, trans_df)
        """
        if coloc_df is None or len(coloc_df) == 0:
            return None, None

        if "trait" not in coloc_df.columns or "data_type" not in coloc_df.columns:
            return coloc_df, None

        # caQTL uses peak IDs in trait column, not gene symbols
        # only filter eQTL, pQTL, sQTL
        qtl_types = {"eQTL", "pQTL", "sQTL"}

        cis_rows = []
        trans_rows = []

        for row in coloc_df.iter_rows(named=True):
            data_type = row.get("data_type")
            trait = row.get("trait")

            # caQTL is always cis
            if data_type == "caQTL":
                cis_rows.append(row)
                continue

            # for other QTLs, check distance to TSS
            if data_type in qtl_types and trait in genes_by_symbol:
                start, end, strand = genes_by_symbol[trait]
                tss = start if strand == "+" else end
                distance = abs(lead_variant_pos - tss)

                if distance <= self._config.cis_distance_bp:
                    cis_rows.append(row)
                else:
                    trans_rows.append(row)
            else:
                # if gene not found or not a QTL, include in cis
                cis_rows.append(row)

        cis_df = pl.DataFrame(cis_rows) if cis_rows else None
        trans_df = pl.DataFrame(trans_rows) if trans_rows else None

        logger.debug(
            f"Filtered cis/trans: {len(coloc_df)} total -> "
            f"{len(cis_rows) if cis_rows else 0} cis, "
            f"{len(trans_rows) if trans_rows else 0} trans"
        )

        return cis_df, trans_df

    def split_by_data_type(
        self, coloc_df: pl.DataFrame | None
    ) -> dict[str, pl.DataFrame]:
        """Split colocalization data by data type.

        Args:
            coloc_df: DataFrame with colocalization data

        Returns:
            Dict mapping data types to DataFrames
        """
        if coloc_df is None or len(coloc_df) == 0:
            return {}

        if "data_type" not in coloc_df.columns:
            return {"unknown": coloc_df}

        result = {}
        for data_type in coloc_df["data_type"].unique().to_list():
            result[data_type] = coloc_df.filter(pl.col("data_type") == data_type)

        return result
