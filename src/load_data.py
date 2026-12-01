import gc
import os
import sys
import time
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv
from psycopg import sql

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
SQL_PATH = PROJECT_ROOT / "sql" / "create_tables.sql"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
EXPECTED_DB = "revaloop"
EXPECTED_USER = "revaloop_user"
EXPECTED_PG_MAJOR = 18

EXPECTED_PKS = {
    "purchase_events": ["dataset_split", "event_row_number"],
    "products": ["dataset_split", "variant_id"],
    "customers": ["dataset_split", "customer_id"],
}

TABLE_SPECS = {
    "products": {
        "dest_columns": (
            "dataset_split", "variant_id", "product_id", "supplier_ref",
            "product_type", "brand_desc", "avg_gbp_price", "avg_discount_value",
            "sales_per_product", "returns_per_product", "product_return_rate",
        ),
        "source_columns": (
            "hash(variantID)", "hash(productID)", "hash(supplierRef)",
            "productType", "brandDesc", "avgGbpPrice", "avgDiscountValue",
            "salesPerProduct", "returnsPerProduct", "productReturnRate",
        ),
        "non_null_ints": ("hash(variantID)",),
        "optional_ints": ("hash(productID)", "hash(supplierRef)"),
        "converters": (int, int, int, str, str, float, float, int, int, float),
    },
    "customers": {
        "dest_columns": (
            "dataset_split", "customer_id", "year_of_birth", "is_male",
            "shipping_country", "premier", "sales_per_customer",
            "returns_per_customer", "customer_return_rate",
        ),
        "source_columns": (
            "hash(customerId)", "yearOfBirth", "isMale", "shippingCountry",
            "premier", "salesPerCustomer", "returnsPerCustomer", "customerReturnRate",
        ),
        "non_null_ints": ("hash(customerId)",),
        "optional_ints": (),
        "converters": (int, int, int, str, int, int, int, float),
    },
    "purchase_events": {
        "dest_columns": ("dataset_split", "event_row_number", "variant_id", "customer_id", "is_returned"),
        "source_columns": ("hash(variantID)", "hash(customerId)", "isReturned"),
        "non_null_ints": ("hash(variantID)", "hash(customerId)", "isReturned"),
        "optional_ints": (),
        "converters": (int, int, int),
    },
}

LOAD_PLAN = (
    ("products", "training", "product_nodes_training.p"),
    ("products", "testing", "product_nodes_testing.p"),
    ("customers", "training", "customer_nodes_training.p"),
    ("customers", "testing", "customer_nodes_testing.p"),
    ("purchase_events", "training", "event_table_training.p"),
    ("purchase_events", "testing", "event_table_testing.p"),
)


def load_db_config():
    if not ENV_PATH.is_file():
        raise FileNotFoundError(f"Missing .env file at {ENV_PATH}")
    load_dotenv(ENV_PATH)

    host = os.getenv("DB_HOST", "").strip()
    port_raw = os.getenv("DB_PORT", "").strip()
    dbname = os.getenv("DB_NAME", "").strip()
    user = os.getenv("DB_USER", "").strip()
    password = os.getenv("DB_PASSWORD")

    missing = [
        name
        for name, val in (("DB_HOST", host), ("DB_PORT", port_raw), ("DB_NAME", dbname), ("DB_USER", user))
        if not val
    ]
    if password is None or password == "":
        missing.append("DB_PASSWORD")
    if missing:
        raise ValueError(f"Missing required environment settings: {missing}")

    if host.lower() not in LOCAL_HOSTS:
        raise ValueError(f"Non-local host rejected: {host}")
    if dbname != EXPECTED_DB:
        raise ValueError(f"Target database must be '{EXPECTED_DB}', got '{dbname}'")
    if user != EXPECTED_USER:
        raise ValueError(f"Database user must be '{EXPECTED_USER}', got '{user}'")

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"DB_PORT must be an integer, got '{port_raw}'") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"DB_PORT must be between 1 and 65535, got {port}")

    return {"host": host, "port": port, "dbname": dbname, "user": user, "password": password}


def verify_connection(conn, cur):
    server_major = conn.info.server_version // 10000
    if server_major != EXPECTED_PG_MAJOR:
        raise ValueError(f"PostgreSQL {EXPECTED_PG_MAJOR} required, got major version {server_major}.")
    cur.execute("SELECT current_database(), current_user")
    db_name, current_user = cur.fetchone()
    if db_name != EXPECTED_DB or current_user != EXPECTED_USER:
        raise ValueError(f"Unexpected connection identity: db={db_name}, user={current_user}")
    print(f"Connected: db={db_name}, user={current_user}, pg_major={server_major}")


def verify_primary_keys(cur):
    cur.execute(
        """
        SELECT c.relname, array_agg(a.attname::text ORDER BY k.ord)
        FROM pg_index i
        JOIN pg_class c ON c.oid = i.indrelid
        JOIN pg_namespace n ON n.oid = c.relnamespace
        JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord) ON TRUE
        JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = k.attnum
        WHERE n.nspname = 'raw' AND i.indisprimary
        GROUP BY c.relname
        """
    )
    actual_pks = dict(cur.fetchall())
    for table_name, expected_cols in EXPECTED_PKS.items():
        if actual_pks.get(table_name) != expected_cols:
            raise ValueError(
                f"Primary key mismatch on raw.{table_name}: expected {expected_cols}, got {actual_pks.get(table_name)}"
            )
    print("Confirmed primary keys on raw.purchase_events, raw.products, raw.customers.")


def validate_dataframe(df, table_name, filename):
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{filename} deserialised to {type(df).__name__}, expected DataFrame.")
    if df.empty:
        raise ValueError(f"{filename} is empty.")

    spec = TABLE_SPECS[table_name]
    col_counts = pd.Series(df.columns).value_counts()
    missing = [c for c in spec["source_columns"] if col_counts.get(c, 0) == 0]
    duplicated = [c for c in spec["source_columns"] if col_counts.get(c, 0) > 1]
    if missing or duplicated:
        raise ValueError(f"{filename} column validation failed (missing={missing}, duplicated={duplicated}).")

    for col in spec["non_null_ints"]:
        series = df[col]
        if not pd.api.types.is_integer_dtype(series.dtype) or series.isna().any():
            raise ValueError(f"{filename} identifier '{col}' must be non-null integer (got {series.dtype}).")

    for col in spec["optional_ints"]:
        series = df[col]
        if not pd.api.types.is_integer_dtype(series.dtype):
            raise ValueError(f"{filename} optional identifier '{col}' must use integer dtype (got {series.dtype}).")

    if table_name == "purchase_events":
        unexpected = set(df["isReturned"].unique()) - {0, 1}
        if unexpected:
            raise ValueError(f"{filename} has invalid isReturned values: {sorted(unexpected)}")


def iter_copy_rows(df_selected, table_name, split, converters):
    rows = df_selected.itertuples(index=False, name=None)
    if table_name == "purchase_events":
        for row_num, row in enumerate(rows, start=1):
            yield (split, row_num, int(row[0]), int(row[1]), int(row[2]))
    else:
        for row in rows:
            yield (split, *(None if pd.isna(val) else conv(val) for val, conv in zip(row, converters)))


def load_pickle_into_table(cur, table_name, split, filename):
    spec = TABLE_SPECS[table_name]
    df = None
    df_selected = None
    try:
        df = pd.read_pickle(RAW_DIR / filename)
        validate_dataframe(df, table_name, filename)
        row_count = int(len(df))
        stats = {"rows": row_count}
        if table_name == "purchase_events":
            returned = int((df["isReturned"] == 1).sum())
            stats.update(
                returned=returned,
                retained=row_count - returned,
                distinct_variants=int(df["hash(variantID)"].nunique()),
                distinct_customers=int(df["hash(customerId)"].nunique()),
            )

        df_selected = df.loc[:, list(spec["source_columns"])]
        del df
        df = None

        copy_query = sql.SQL("COPY {}.{} ({}) FROM STDIN").format(
            sql.Identifier("raw"),
            sql.Identifier(table_name),
            sql.SQL(", ").join(sql.Identifier(col) for col in spec["dest_columns"]),
        )
        with cur.copy(copy_query) as copy:
            for record in iter_copy_rows(df_selected, table_name, split, spec["converters"]):
                copy.write_row(record)
        return stats
    finally:
        del df_selected, df
        gc.collect()


def reconcile_tables(cur, source_stats):
    for table_name in ("products", "customers"):
        cur.execute(
            sql.SQL("SELECT dataset_split, COUNT(*) FROM {}.{} GROUP BY dataset_split").format(
                sql.Identifier("raw"), sql.Identifier(table_name)
            )
        )
        db_counts = dict(cur.fetchall())
        for split in ("training", "testing"):
            expected = source_stats[(table_name, split)]["rows"]
            actual = db_counts.get(split, 0)
            if actual != expected:
                raise ValueError(f"Count mismatch on raw.{table_name} ({split}): db={actual}, source={expected}")
            print(f"Reconciled raw.{table_name} ({split}): {actual:,} rows")

    cur.execute(
        """
        SELECT dataset_split, COUNT(*),
               SUM(CASE WHEN is_returned = 1 THEN 1 ELSE 0 END),
               SUM(CASE WHEN is_returned = 0 THEN 1 ELSE 0 END),
               COUNT(DISTINCT variant_id), COUNT(DISTINCT customer_id),
               MIN(event_row_number), MAX(event_row_number)
        FROM raw.purchase_events
        GROUP BY dataset_split
        """
    )
    event_rows = {row[0]: row[1:] for row in cur.fetchall()}
    for split in ("training", "testing"):
        src = source_stats[("purchase_events", split)]
        db_cnt, db_ret, db_keep, db_var, db_cust, min_row, max_row = event_rows[split]
        expected_tuple = (
            src["rows"], src["returned"], src["retained"],
            src["distinct_variants"], src["distinct_customers"], 1, src["rows"],
        )
        if (db_cnt, db_ret, db_keep, db_var, db_cust, min_row, max_row) != expected_tuple:
            raise ValueError(f"Event reconciliation mismatch for {split}.")
        print(
            f"Reconciled raw.purchase_events ({split}): rows={db_cnt:,}, "
            f"returned={db_ret:,}, retained={db_keep:,}, "
            f"distinct_variants={db_var:,}, distinct_customers={db_cust:,}, "
            f"row_num_range=[{min_row:,}, {max_row:,}]"
        )


def main():
    start_time = time.perf_counter()
    try:
        db_config = load_db_config()
        if not SQL_PATH.is_file():
            raise FileNotFoundError(f"Missing schema SQL file: {SQL_PATH}")
        for _, _, filename in LOAD_PLAN:
            if not (RAW_DIR / filename).is_file():
                raise FileNotFoundError(f"Missing source dataset file: {RAW_DIR / filename}")
        schema_sql = SQL_PATH.read_text(encoding="utf-8")

        with psycopg.connect(**db_config, autocommit=False) as conn:
            try:
                with conn.cursor() as cur:
                    verify_connection(conn, cur)
                    cur.execute(schema_sql)
                    verify_primary_keys(cur)
                    cur.execute("TRUNCATE TABLE raw.purchase_events, raw.products, raw.customers")

                    source_stats = {}
                    for table_name, split, filename in LOAD_PLAN:
                        t0 = time.perf_counter()
                        stats = load_pickle_into_table(cur, table_name, split, filename)
                        source_stats[(table_name, split)] = stats
                        print(
                            f"Loaded {filename} -> raw.{table_name} ({split}): "
                            f"{stats['rows']:,} rows in {time.perf_counter() - t0:.2f}s"
                        )

                    reconcile_tables(cur, source_stats)
                conn.commit()
                print("Ingestion transaction committed successfully.")
            except Exception:
                conn.rollback()
                raise

            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT pg_size_pretty(pg_database_size(current_database())), "
                        "pg_database_size(current_database())"
                    )
                    size_pretty, size_bytes = cur.fetchone()
                    print(f"Database size after commit: {size_pretty} ({size_bytes:,} bytes)")
            except Exception as size_exc:
                print(
                    f"WARNING: Ingestion committed successfully, but database size reporting failed: "
                    f"{type(size_exc).__name__}: {size_exc}",
                    file=sys.stderr,
                )

        print(f"Completed successfully in {time.perf_counter() - start_time:.2f}s")
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
