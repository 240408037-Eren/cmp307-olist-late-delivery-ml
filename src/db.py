"""PostgreSQL connection helpers for the Olist ML project."""

import os
import psycopg
from psycopg.rows import dict_row


def get_dsn() -> str:
    """Return PostgreSQL connection string from environment or Docker defaults."""
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5432")
    dbname = os.getenv("PGDATABASE", "olist_ml")
    user = os.getenv("PGUSER", "postgres")
    password = os.getenv("PGPASSWORD", "postgres")
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"


def get_connection(autocommit: bool = False) -> psycopg.Connection:
    """Open a psycopg connection to PostgreSQL."""
    return psycopg.connect(get_dsn(), autocommit=autocommit, row_factory=dict_row)
