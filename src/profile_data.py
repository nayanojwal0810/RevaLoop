"""Memory-conscious profiling for the six ASOS GraphReturns pickle DataFrames."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_FILES = (
    "event_table_training.p",
    "event_table_testing.p",
    "product_nodes_training.p",
    "product_nodes_testing.p",
    "customer_nodes_training.p",
    "customer_nodes_testing.p",
)

STRING_CHUNK_SIZE = 200_000


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string with exact bytes."""
    units = ("B", "KB", "MB", "GB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{num_bytes:,} B"
            return f"{size:.2f} MB ({num_bytes:,} B)" if unit == "MB" else f"{size:.2f} {unit} ({num_bytes:,} B)"
        size /= 1024.0
    return f"{num_bytes:,} B"


def infer_dataset_meta(filename: str) -> tuple[str, str]:
    """Infer table group and dataset split from the expected filename."""
    stem = Path(filename).stem.lower()
    split = "training" if "training" in stem else "testing" if "testing" in stem else "unknown"
    if stem.startswith("event_table"):
        table_kind = "event"
    elif stem.startswith("product_nodes"):
        table_kind = "product"
    elif stem.startswith("customer_nodes"):
        table_kind = "customer"
    else:
        table_kind = "other"
    return table_kind, split


def profile_index(index: pd.Index) -> dict[str, Any]:
    """Inspect index structure without resetting or modifying the index."""
    index_type = type(index).__name__
    nlevels = index.nlevels
    names = list(index.names) if nlevels > 1 else [index.name]
    is_unique = bool(index.is_unique)

    if isinstance(index, pd.MultiIndex):
        missing_count = sum(int(index.get_level_values(lvl).isna().sum()) for lvl in range(nlevels))
    else:
        missing_count = int(index.isna().sum())

    named_identifiers = [
        str(name)
        for name in names
        if name is not None and any(tok in str(name).lower() for tok in ("id", "key", "cust", "prod", "var", "node"))
    ]
    is_range_index = isinstance(index, pd.RangeIndex)
    identifiers_in_index = bool(named_identifiers) or not is_range_index
    range_desc = f"start={index.start}, stop={index.stop}, step={index.step}" if is_range_index else None

    return {
        "index_type": index_type,
        "index_names": names,
        "nlevels": nlevels,
        "is_unique": is_unique,
        "missing_count": missing_count,
        "identifiers_in_index": identifiers_in_index,
        "named_identifiers": named_identifiers,
        "range_desc": range_desc,
        "dtype": str(index.dtype) if not isinstance(index, pd.MultiIndex) else [str(dt) for dt in index.dtypes],
    }


def count_empty_and_whitespace(series: pd.Series) -> tuple[int, int]:
    """Count exact empty strings and whitespace-only strings in chunks."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.cat.categories
        empty_codes = {code for code, val in enumerate(cats) if isinstance(val, str) and val == ""}
        ws_codes = {code for code, val in enumerate(cats) if isinstance(val, str) and val != "" and val.strip() == ""}
        if not empty_codes and not ws_codes:
            return 0, 0
        codes = series.cat.codes
        empty_count = int(codes.isin(empty_codes).sum()) if empty_codes else 0
        ws_count = int(codes.isin(ws_codes).sum()) if ws_codes else 0
        return empty_count, ws_count

    if not (pd.api.types.is_string_dtype(series.dtype) or series.dtype == object):
        return 0, 0

    empty_count = 0
    ws_count = 0
    total = len(series)
    for start in range(0, total, STRING_CHUNK_SIZE):
        chunk = series.iloc[start : start + STRING_CHUNK_SIZE]
        for val in chunk:
            if isinstance(val, str):
                if val == "":
                    empty_count += 1
                elif val.strip() == "":
                    ws_count += 1
    return empty_count, ws_count


def count_infinite_values(series: pd.Series) -> int:
    """Count +inf and -inf values for numeric float columns."""
    if not pd.api.types.is_float_dtype(series.dtype):
        return 0
    arr = series.to_numpy(na_value=0.0, copy=False)
    return int(np.isinf(arr).sum())


def profile_columns(df: pd.DataFrame) -> tuple[list[dict[str, Any]], int, list[str]]:
    """Sequentially compute memory usage, dtypes, and data quality stats per column."""
    row_count = len(df)
    total_memory_bytes = int(df.index.memory_usage(deep=True))
    column_profiles: list[dict[str, Any]] = []
    abnormalities: list[str] = []

    duplicated_cols = df.columns[df.columns.duplicated()].tolist()
    if duplicated_cols:
        abnormalities.append(f"Duplicate column names detected: {duplicated_cols}")

    if row_count == 0:
        abnormalities.append("DataFrame has 0 rows.")

    for pos in range(len(df.columns)):
        col_name = df.columns[pos]
        series = df.iloc[:, pos]
        col_mem = int(series.memory_usage(index=False, deep=True))
        total_memory_bytes += col_mem

        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / row_count * 100.0) if row_count > 0 else 0.0
        empty_count, ws_count = count_empty_and_whitespace(series)
        inf_count = count_infinite_values(series)

        if missing_count == row_count and row_count > 0:
            abnormalities.append(f"Column '{col_name}' is 100% missing.")

        if series.dtype == object:
            inferred = pd.api.types.infer_dtype(series, skipna=True)
            if inferred.startswith("mixed"):
                abnormalities.append(f"Column '{col_name}' has mixed object types ({inferred}).")

        column_profiles.append(
            {
                "name": str(col_name),
                "dtype": str(series.dtype),
                "memory_bytes": col_mem,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "empty_string_count": empty_count,
                "whitespace_only_count": ws_count,
                "infinite_count": inf_count,
            }
        )

    return column_profiles, total_memory_bytes, abnormalities


def is_identifier_name(name: str) -> bool:
    """Check whether a column or index name looks like an entity or hash key."""
    lower = name.lower()
    if "return_code" in lower or "returnrate" in lower:
        return False
    if lower.startswith("hash("):
        return True
    return lower.endswith(("id", "_key", "key", "ref"))


def profile_identifier_series(label: str, series: pd.Series) -> dict[str, Any]:
    """Compute distinct, missing, uniqueness, and repetition metrics for a key series."""
    total = len(series)
    missing = int(series.isna().sum())
    non_null = total - missing
    distinct_non_null = int(series.nunique(dropna=True))
    is_unique = bool(non_null == distinct_non_null and missing == 0)
    is_unique_non_null = bool(non_null == distinct_non_null)
    repeated_rows = non_null - distinct_non_null

    return {
        "field": label,
        "dtype": str(series.dtype),
        "non_null_count": non_null,
        "distinct_non_null_count": distinct_non_null,
        "missing_count": missing,
        "is_unique_overall": is_unique,
        "is_unique_non_null": is_unique_non_null,
        "repeated_record_count": repeated_rows,
    }


def profile_identifiers(df: pd.DataFrame, index_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Profile identifier fields found in the index and columns without printing values."""
    results: list[dict[str, Any]] = []

    if index_info["identifiers_in_index"]:
        if isinstance(df.index, pd.MultiIndex):
            for lvl, lvl_name in enumerate(df.index.names):
                label = f"index[{lvl_name if lvl_name is not None else lvl}]"
                if lvl_name is None or is_identifier_name(str(lvl_name)):
                    results.append(profile_identifier_series(label, df.index.get_level_values(lvl).to_series()))
        else:
            lvl_name = df.index.name
            label = f"index[{lvl_name}]" if lvl_name is not None else "index"
            results.append(profile_identifier_series(label, df.index.to_series()))

    for pos in range(len(df.columns)):
        col_name = str(df.columns[pos])
        if is_identifier_name(col_name):
            results.append(profile_identifier_series(col_name, df.iloc[:, pos]))

    return results


def find_return_label_column(df: pd.DataFrame) -> str | None:
    """Identify the binary return label column using documented naming patterns."""
    candidates = [str(col) for col in df.columns]
    exact_priority = ("is_returned", "isreturned", "returned", "return_label", "label", "target", "y")
    lower_map = {col.lower(): col for col in candidates}
    for key in exact_priority:
        if key in lower_map:
            return lower_map[key]
    for col in candidates:
        if "return" in col.lower() and "rate" not in col.lower() and "reason" not in col.lower():
            return col
    return None


def profile_event_table(df: pd.DataFrame) -> dict[str, Any]:
    """Profile return-label distribution and reconciliation for an event table."""
    label_col = find_return_label_column(df)
    if label_col is None:
        return {"label_column": None, "error": "Could not identify return-label column."}

    series = df[label_col]
    total_rows = len(df)
    missing_labels = int(series.isna().sum())
    counts = series.value_counts(dropna=True)

    distribution = {repr(k): int(v) for k, v in counts.items()}
    valid_count = int(counts.sum())
    reconciles = (valid_count + missing_labels) == total_rows

    # Check standard binary return encoding (0=retained, 1=returned per arXiv:2302.14096)
    normalized_keys = set()
    returned_count = None
    retained_count = None
    unexpected_labels: dict[str, int] = {}

    is_binary_numeric_or_bool = True
    for key, cnt in counts.items():
        if isinstance(key, (bool, np.bool_)):
            normalized_keys.add(int(key))
        elif isinstance(key, (int, np.integer, float, np.floating)) and key in (0, 1):
            normalized_keys.add(int(key))
        else:
            is_binary_numeric_or_bool = False
            unexpected_labels[repr(key)] = int(cnt)

    if is_binary_numeric_or_bool and normalized_keys.issubset({0, 1}) and len(normalized_keys) > 0:
        returned_count = sum(
            int(cnt)
            for key, cnt in counts.items()
            if (isinstance(key, (bool, np.bool_)) and bool(key))
            or (not isinstance(key, (bool, np.bool_)) and key == 1)
        )
        retained_count = sum(
            int(cnt)
            for key, cnt in counts.items()
            if (isinstance(key, (bool, np.bool_)) and not bool(key))
            or (not isinstance(key, (bool, np.bool_)) and key == 0)
        )
        return_rate = (returned_count / valid_count) if valid_count > 0 else None
    else:
        return_rate = None

    return {
        "label_column": label_col,
        "dtype": str(series.dtype),
        "total_rows": total_rows,
        "valid_labelled_count": valid_count,
        "missing_labels": missing_labels,
        "distribution": distribution,
        "unexpected_labels": unexpected_labels,
        "returned_count": returned_count,
        "retained_count": retained_count,
        "observed_return_rate": return_rate,
        "reconciles": reconciles,
    }


def profile_product_table(df: pd.DataFrame) -> dict[str, Any]:
    """Profile product attributes and numeric price-field statistics."""
    groups: dict[str, list[str]] = {
        "product_identifiers": [],
        "product_variants": [],
        "product_categories": [],
        "brands": [],
        "prices": [],
        "historical_returns": [],
        "other_attributes": [],
    }

    name_counts = pd.Series(df.columns).value_counts().to_dict()
    distinct_counts: dict[str, int] = {}
    price_stats: dict[str, dict[str, Any]] = {}

    for pos in range(len(df.columns)):
        name = str(df.columns[pos])
        label = f"{name} [col {pos}]" if name_counts.get(df.columns[pos], 1) > 1 else name
        low = name.lower()
        series = df.iloc[:, pos]

        is_price = False
        if "return" in low:
            groups["historical_returns"].append(label)
        elif "variant" in low or "sku" in low or "size" in low or "colour" in low or "color" in low:
            groups["product_variants"].append(label)
        elif any(tok in low for tok in ("product", "prod", "item")) and any(tok in low for tok in ("id", "key", "node")):
            groups["product_identifiers"].append(label)
        elif any(tok in low for tok in ("cat", "type", "dept", "division", "class", "group")):
            groups["product_categories"].append(label)
        elif "brand" in low:
            groups["brands"].append(label)
        elif "price" in low or "cost" in low or "value" in low or "amount" in low:
            groups["prices"].append(label)
            is_price = True
        else:
            groups["other_attributes"].append(label)

        if not pd.api.types.is_float_dtype(series.dtype):
            distinct_counts[label] = int(series.nunique(dropna=True))

        if is_price and pd.api.types.is_numeric_dtype(series.dtype):
            non_null = series.dropna()
            non_null_count = int(len(non_null))
            if non_null_count > 0:
                price_stats[label] = {
                    "non_null_count": non_null_count,
                    "min": float(non_null.min()),
                    "max": float(non_null.max()),
                    "mean": float(non_null.mean()),
                    "median": float(non_null.median()),
                    "zero_count": int((non_null == 0).sum()),
                    "negative_count": int((non_null < 0).sum()),
                }
            else:
                price_stats[label] = {
                    "non_null_count": 0,
                    "min": None,
                    "max": None,
                    "mean": None,
                    "median": None,
                    "zero_count": 0,
                    "negative_count": 0,
                }

    return {
        "field_groups": groups,
        "distinct_counts": distinct_counts,
        "price_stats": price_stats,
    }


def profile_customer_table(df: pd.DataFrame) -> dict[str, Any]:
    """Profile customer attribute columns and relevant distinct counts."""
    groups: dict[str, list[str]] = {
        "customer_identifiers": [],
        "country_or_market": [],
        "historical_purchases": [],
        "historical_returns": [],
        "other_attributes": [],
    }

    name_counts = pd.Series(df.columns).value_counts().to_dict()
    distinct_counts: dict[str, int] = {}

    for pos in range(len(df.columns)):
        name = str(df.columns[pos])
        label = f"{name} [col {pos}]" if name_counts.get(df.columns[pos], 1) > 1 else name
        low = name.lower()
        series = df.iloc[:, pos]

        if "return" in low:
            groups["historical_returns"].append(label)
        elif any(tok in low for tok in ("customer", "cust", "user", "client")) and any(
            tok in low for tok in ("id", "key", "node")
        ):
            groups["customer_identifiers"].append(label)
        elif any(tok in low for tok in ("country", "market", "region", "site", "shipping")):
            groups["country_or_market"].append(label)
        elif any(tok in low for tok in ("purchase", "order", "buy", "bought", "spend", "sales", "items")):
            groups["historical_purchases"].append(label)
        else:
            groups["other_attributes"].append(label)

        if not pd.api.types.is_float_dtype(series.dtype):
            distinct_counts[label] = int(series.nunique(dropna=True))

    return {
        "field_groups": groups,
        "distinct_counts": distinct_counts,
    }


def profile_single_file(file_path: Path) -> dict[str, Any]:
    """Load and profile one pickle file, releasing the DataFrame before returning."""
    rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
    file_size = file_path.stat().st_size
    table_kind, split = infer_dataset_meta(file_path.name)

    obj = pd.read_pickle(file_path)
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"{rel_path} deserialised to {type(obj).__name__}, expected pandas.DataFrame.")

    df: pd.DataFrame = obj
    del obj

    try:
        row_count = int(len(df))
        col_count = int(len(df.columns))
        col_names = [str(c) for c in df.columns]
        index_info = profile_index(df.index)
        col_profiles, total_mem_bytes, abnormalities = profile_columns(df)
        id_profiles = profile_identifiers(df, index_info)

        specific_profile: dict[str, Any] = {}
        if table_kind == "event":
            specific_profile = profile_event_table(df)
        elif table_kind == "product":
            specific_profile = profile_product_table(df)
        elif table_kind == "customer":
            specific_profile = profile_customer_table(df)
    finally:
        del df
        gc.collect()

    return {
        "relative_path": rel_path,
        "filename": file_path.name,
        "table_kind": table_kind,
        "split": split,
        "file_size_bytes": file_size,
        "row_count": row_count,
        "col_count": col_count,
        "col_names": col_names,
        "estimated_memory_bytes": total_mem_bytes,
        "index_info": index_info,
        "column_profiles": col_profiles,
        "abnormalities": abnormalities,
        "identifier_profiles": id_profiles,
        "specific_profile": specific_profile,
    }


def print_file_summary(summary: dict[str, Any]) -> None:
    """Print detailed profiling results for one dataset file."""
    print(f"\n=== {summary['relative_path']} ===")
    print(f"Split: {summary['split']} | Kind: {summary['table_kind']}")
    print(f"File size: {format_bytes(summary['file_size_bytes'])}")
    print(f"Shape: {summary['row_count']:,} rows x {summary['col_count']} columns")
    print(f"Estimated DataFrame memory usage: {format_bytes(summary['estimated_memory_bytes'])}")

    idx = summary["index_info"]
    range_extra = f", range=({idx['range_desc']})" if idx.get("range_desc") else ""
    print(
        f"Index: type={idx['index_type']}, names={idx['index_names']}, "
        f"levels={idx['nlevels']}, unique={idx['is_unique']}, "
        f"missing={idx['missing_count']:,}, dtype={idx['dtype']}{range_extra}, "
        f"identifiers_in_index={idx['identifiers_in_index']}"
    )

    print("Columns and quality:")
    for col in summary["column_profiles"]:
        print(
            f"  - {col['name']} ({col['dtype']}): "
            f"missing={col['missing_count']:,} ({col['missing_pct']:.4f}%), "
            f"empty_str={col['empty_string_count']:,}, "
            f"whitespace_only={col['whitespace_only_count']:,}, "
            f"inf={col['infinite_count']:,}, "
            f"mem={format_bytes(col['memory_bytes'])}"
        )

    if summary["abnormalities"]:
        print("Structural abnormalities:")
        for issue in summary["abnormalities"]:
            print(f"  - {issue}")
    else:
        print("Structural abnormalities: none")

    if summary["identifier_profiles"]:
        print("Identifiers:")
        for ident in summary["identifier_profiles"]:
            print(
                f"  - {ident['field']} ({ident['dtype']}): "
                f"non_null={ident['non_null_count']:,}, "
                f"distinct_non_null={ident['distinct_non_null_count']:,}, "
                f"missing={ident['missing_count']:,}, "
                f"unique_overall={ident['is_unique_overall']}, "
                f"unique_non_null={ident['is_unique_non_null']}, "
                f"repeated_records={ident['repeated_record_count']:,}"
            )

    spec = summary["specific_profile"]
    if summary["table_kind"] == "event":
        print("Event return label:")
        if spec.get("label_column") is None:
            print(f"  - {spec.get('error')}")
        else:
            print(
                f"  - Column: {spec['label_column']} ({spec['dtype']}) | "
                f"valid={spec['valid_labelled_count']:,}, missing={spec['missing_labels']:,}, "
                f"reconciles_with_row_count={spec['reconciles']}"
            )
            print(f"  - Distribution: {spec['distribution']}")
            if spec["unexpected_labels"]:
                print(f"  - Unexpected labels: {spec['unexpected_labels']}")
            if spec["returned_count"] is not None:
                rate_pct = spec["observed_return_rate"] * 100.0 if spec["observed_return_rate"] is not None else 0.0
                print(
                    f"  - Returned={spec['returned_count']:,}, "
                    f"Retained={spec['retained_count']:,}, "
                    f"Observed return rate={rate_pct:.4f}%"
                )

    elif summary["table_kind"] == "product":
        print("Product field groups:")
        for grp, cols in spec["field_groups"].items():
            if cols:
                print(f"  - {grp}: {cols}")
        print(f"Product non-float distinct counts: {spec['distinct_counts']}")
        if spec["price_stats"]:
            print("Price statistics:")
            for col, stats in spec["price_stats"].items():
                print(f"  - {col}: {stats}")

    elif summary["table_kind"] == "customer":
        print("Customer field groups:")
        for grp, cols in spec["field_groups"].items():
            if cols:
                print(f"  - {grp}: {cols}")
        print(f"Customer non-float distinct counts: {spec['distinct_counts']}")


def print_relationship_summary(summaries: list[dict[str, Any]]) -> None:
    """Identify candidate join keys across event, product, and customer tables."""
    print("\n=== Candidate Dataset Relationships (Schema-Based Only) ===")
    key_map: dict[str, list[dict[str, Any]]] = {}

    for summary in summaries:
        for ident in summary["identifier_profiles"]:
            field = ident["field"]
            norm = field.removeprefix("index[").removesuffix("]")
            key_map.setdefault(norm, []).append(
                {
                    "file": summary["filename"],
                    "kind": summary["table_kind"],
                    "split": summary["split"],
                    "field": field,
                    "dtype": ident["dtype"],
                    "unique_overall": ident["is_unique_overall"],
                    "unique_non_null": ident["is_unique_non_null"],
                }
            )

    for key_name, occurrences in sorted(key_map.items()):
        if len(occurrences) < 2:
            continue
        dtypes = {occ["dtype"] for occ in occurrences}
        print(f"Candidate key '{key_name}' (dtypes={sorted(dtypes)}, compatible_dtypes={len(dtypes) == 1}):")
        for occ in occurrences:
            print(
                f"  - {occ['file']} ({occ['kind']}, {occ['split']}): "
                f"field={occ['field']}, dtype={occ['dtype']}, "
                f"unique_overall={occ['unique_overall']}, unique_non_null={occ['unique_non_null']}"
            )


def main() -> int:
    """Profile all six ASOS GraphReturns pickle files sequentially."""
    start_time = time.perf_counter()

    if not RAW_DIR.exists() or not RAW_DIR.is_dir():
        print(f"ERROR: Raw directory not found: {RAW_DIR}", file=sys.stderr)
        return 1

    missing_files = [name for name in EXPECTED_FILES if not (RAW_DIR / name).is_file()]
    if missing_files:
        print(f"ERROR: Missing expected dataset file(s): {missing_files}", file=sys.stderr)
        return 1

    summaries: list[dict[str, Any]] = []
    failed: list[tuple[str, str]] = []

    for filename in EXPECTED_FILES:
        file_path = RAW_DIR / filename
        try:
            summary = profile_single_file(file_path)
            print_file_summary(summary)
            summaries.append(summary)
        except Exception as exc:
            failed.append((filename, f"{type(exc).__name__}: {exc}"))
            print(f"\nERROR profiling {filename}: {type(exc).__name__}: {exc}", file=sys.stderr)

    if summaries:
        print_relationship_summary(summaries)

    elapsed = time.perf_counter() - start_time
    print("\n=== Execution Summary ===")
    print(f"Successfully profiled files: {len(summaries)}/{len(EXPECTED_FILES)}")
    print(f"Failed files: {len(failed)}")
    print(f"Elapsed time: {elapsed:.2f} seconds")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
