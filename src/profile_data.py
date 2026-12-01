import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CHUNK_SIZE = 200_000

DATASET_FILES = (
    ("event_table_training.p", "event", "training"),
    ("event_table_testing.p", "event", "testing"),
    ("product_nodes_training.p", "product", "training"),
    ("product_nodes_testing.p", "product", "testing"),
    ("customer_nodes_training.p", "customer", "training"),
    ("customer_nodes_testing.p", "customer", "testing"),
)


def format_bytes(num_bytes):
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{num_bytes:,} B" if unit == "B" else f"{size:.2f} {unit} ({num_bytes:,} B)"
        size /= 1024.0


def require_unique_columns(df, required_columns):
    counts = pd.Series(df.columns).value_counts()
    missing = [col for col in required_columns if counts.get(col, 0) == 0]
    duplicated = [col for col in required_columns if counts.get(col, 0) > 1]
    if missing or duplicated:
        raise ValueError(f"Required column check failed (missing={missing}, duplicated={duplicated}).")


def count_empty_and_whitespace(series):
    if not (pd.api.types.is_string_dtype(series.dtype) or series.dtype == object):
        return 0, 0
    empty_count = 0
    ws_count = 0
    for start in range(0, len(series), CHUNK_SIZE):
        for val in series.iloc[start : start + CHUNK_SIZE]:
            if isinstance(val, str):
                if val == "":
                    empty_count += 1
                elif val.strip() == "":
                    ws_count += 1
    return empty_count, ws_count


def profile_common(df, file_path, split):
    row_count, col_count = df.shape
    total_mem = int(df.index.memory_usage(deep=True))
    col_positions = {}
    for pos, name in enumerate(df.columns):
        col_positions.setdefault(str(name), []).append(pos)
    duplicates = {name: positions for name, positions in col_positions.items() if len(positions) > 1}

    print(f"\n=== {file_path.name} ({split}) ===")
    print(f"File size: {format_bytes(file_path.stat().st_size)}")
    print(f"Rows: {row_count:,} | Columns: {col_count}")
    print(
        f"Source index (not confirmed identifier): type={type(df.index).__name__}, "
        f"name={df.index.name!r}, unique={bool(df.index.is_unique)}, "
        f"missing={int(df.index.isna().sum()):,}"
    )
    print(f"Duplicate columns: {duplicates if duplicates else 'none'}")
    print("Columns:")

    for pos in range(col_count):
        series = df.iloc[:, pos]
        total_mem += int(series.memory_usage(index=False, deep=True))
        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / row_count * 100.0) if row_count else 0.0
        empty_count, ws_count = count_empty_and_whitespace(series)
        inf_count = int(np.isinf(series.to_numpy(na_value=0.0, copy=False)).sum()) if pd.api.types.is_float_dtype(series.dtype) else 0
        print(
            f"  [{pos}] {df.columns[pos]} ({series.dtype}): "
            f"missing={missing_count:,} ({missing_pct:.4f}%), "
            f"empty={empty_count:,}, whitespace={ws_count:,}, inf={inf_count:,}"
        )

    print(f"Estimated DataFrame memory usage: {format_bytes(total_mem)}")


def profile_event_table(df):
    require_unique_columns(df, ("hash(variantID)", "hash(customerId)", "isReturned"))
    row_count = len(df)
    print("Event identifiers:")
    for col in ("hash(variantID)", "hash(customerId)"):
        series = df[col]
        missing = int(series.isna().sum())
        distinct = int(series.nunique(dropna=True))
        repeated = (row_count - missing) - distinct
        print(f"  - {col}: distinct={distinct:,}, missing={missing:,}, repeated_beyond_first={repeated:,}")

    labels = df["isReturned"]
    missing_labels = int(labels.isna().sum())
    counts = labels.value_counts(dropna=False)
    distribution = {repr(k): int(v) for k, v in counts.items()}
    print(f"Return label (isReturned): distribution={distribution}, missing={missing_labels:,}")

    unexpected = [val for val in counts.index if pd.notna(val) and val not in (0, 1)]
    if missing_labels > 0 or unexpected:
        raise ValueError(f"Invalid isReturned labels (missing={missing_labels}, unexpected={unexpected}).")

    returned = int(counts.get(1, 0))
    retained = int(counts.get(0, 0))
    valid_events = returned + retained
    return_rate = (returned / valid_events * 100.0) if valid_events else 0.0
    reconciles = valid_events == row_count
    print(
        f"  Returned={returned:,}, Retained={retained:,}, "
        f"Return rate={return_rate:.4f}%, Reconciles={reconciles}"
    )


def profile_product_table(df):
    required = (
        "hash(variantID)",
        "hash(productID)",
        "hash(supplierRef)",
        "productType",
        "brandDesc",
        "avgGbpPrice",
        "avgDiscountValue",
    )
    require_unique_columns(df, required)
    row_count = len(df)

    print("Product identifiers:")
    for col in ("hash(variantID)", "hash(productID)", "hash(supplierRef)"):
        series = df[col]
        missing = int(series.isna().sum())
        distinct = int(series.nunique(dropna=True))
        is_unique = missing == 0 and distinct == row_count
        print(f"  - {col}: distinct={distinct:,}, missing={missing:,}, unique={is_unique}")

    print(
        f"Product attributes: distinct productType={int(df['productType'].nunique(dropna=True)):,}, "
        f"distinct brandDesc={int(df['brandDesc'].nunique(dropna=True)):,}"
    )
    print("Product average price fields (not actual transaction revenue):")
    for col in ("avgGbpPrice", "avgDiscountValue"):
        non_null = df[col].dropna()
        print(
            f"  - {col}: non_null={len(non_null):,}, min={non_null.min():.2f}, "
            f"max={non_null.max():.2f}, mean={non_null.mean():.4f}, median={non_null.median():.2f}, "
            f"zero={int((non_null == 0).sum()):,}, negative={int((non_null < 0).sum()):,}"
        )


def profile_customer_table(df):
    required = ("hash(customerId)", "shippingCountry", "yearOfBirth", "isMale", "premier")
    require_unique_columns(df, required)
    row_count = len(df)

    cust_id = df["hash(customerId)"]
    missing = int(cust_id.isna().sum())
    distinct = int(cust_id.nunique(dropna=True))
    is_unique = missing == 0 and distinct == row_count
    print(f"Customer identifier (hash(customerId)): distinct={distinct:,}, missing={missing:,}, unique={is_unique}")

    attr_counts = {col: int(df[col].nunique(dropna=True)) for col in ("shippingCountry", "yearOfBirth", "isMale", "premier")}
    print(f"Customer attribute distinct counts: {attr_counts}")


def main():
    start_time = time.perf_counter()
    handlers = {
        "event": profile_event_table,
        "product": profile_product_table,
        "customer": profile_customer_table,
    }
    succeeded = 0
    failed = 0

    for filename, kind, split in DATASET_FILES:
        file_path = RAW_DIR / filename
        if not file_path.is_file():
            print(f"\nERROR: Missing required dataset file: {file_path}", file=sys.stderr)
            failed += 1
            continue

        df = None
        try:
            obj = pd.read_pickle(file_path)
            if not isinstance(obj, pd.DataFrame):
                raise TypeError(f"{filename} loaded {type(obj).__name__}, expected DataFrame.")
            df = obj
            del obj
            profile_common(df, file_path, split)
            handlers[kind](df)
            succeeded += 1
        except Exception as exc:
            failed += 1
            print(f"\nERROR profiling {filename}: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            if df is not None:
                del df
            gc.collect()

    elapsed = time.perf_counter() - start_time
    print(f"\n=== Summary: {succeeded}/{len(DATASET_FILES)} profiled, {failed} failed in {elapsed:.2f}s ===")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
