#!/usr/bin/env python3
"""Read-only startup check for an existing RPC or Baomu Hindsight database."""
import argparse
import asyncio
import os
import sys


MODEL = "nemotron-3.5-embed-1b-q8_0"
WIDTH = 1536
STORED_MODEL = f"openai:{MODEL}:{WIDTH}"
CLIENT_SETTINGS = {
    "PROVIDER": "openai",
    "OPENAI_MODEL": MODEL,
    "OPENAI_DIMENSIONS": str(WIDTH),
    "QUERY_PREFIX": "query: ",
    "PASSAGE_PREFIX": "passage: ",
}
TABLES = {"mental_models", "memory_units"}


def validate_client(env):
    for suffix, value in CLIENT_SETTINGS.items():
        key = "HINDSIGHT_API_EMBEDDINGS_" + suffix
        if env.get(key) != value:
            raise ValueError(f"{key} differs from the stored Nemotron contract")


def validate_catalog(rows):
    observed = {row["relname"]: (row["vector_type"], row["model_id"]) for row in rows}
    expected = {name: (f"vector({WIDTH})", STORED_MODEL) for name in TABLES}
    if observed != expected:
        raise ValueError("Missing or incompatible Hindsight embedding columns or model markers")


async def verify(schema):
    # The credential stays in the existing client process environment. Never
    # echo it, pass it on a command line, or include SQL errors in health logs.
    import asyncpg

    validate_client(os.environ)
    dsn = os.environ.get("HINDSIGHT_API_DATABASE_URL")
    if not dsn:
        raise ValueError("HINDSIGHT_API_DATABASE_URL is missing")
    try:
        conn = await asyncpg.connect(dsn, timeout=5, command_timeout=5)
        try:
            async with conn.transaction(readonly=True):
                rows = await conn.fetch("""
                    SELECT c.relname, format_type(a.atttypid, a.atttypmod) AS vector_type,
                           col_description(a.attrelid, a.attnum) AS model_id
                    FROM pg_attribute a
                    JOIN pg_class c ON c.oid = a.attrelid
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = $1 AND c.relname = ANY($2::text[])
                      AND a.attname = 'embedding' AND NOT a.attisdropped AND c.relkind IN ('r', 'p')
                """, schema, list(TABLES))
        finally:
            await conn.close(timeout=3)
    except Exception:
        raise RuntimeError("Unable to read the Hindsight embedding catalog") from None
    validate_catalog(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", default="public")
    args = parser.parse_args()
    try:
        asyncio.run(verify(args.schema))
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    print("Hindsight client prefixes, dimensions, and both stored embedding identities verified")
