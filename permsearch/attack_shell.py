"""Test helper for attack rounds: run SQL as the search login with a valid token for one seat.

Usage: python -m permsearch.attack_shell <person or 'nobody'> "<sql>" ["<sql>" ...]
Each SQL string runs in one transaction; {TOKEN} in it is replaced by a valid, quoted token for
the person (or the string 'none' for 'nobody'). This stands in for an attacker who controls the
search service itself: the strongest position short of the database owner.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .gateway import make_token

URL = "postgresql://ps_search@127.0.0.1:5432/postgres"
KEY = Path("/tmp/erb") / "gateway.key"


def main() -> None:
    """Run each statement and print up to 30 rows of each result."""
    import psycopg

    person, stmts = sys.argv[1], sys.argv[2:]
    token = make_token(person, KEY.read_bytes()) if person != "nobody" else "none"
    with psycopg.connect(URL) as conn, conn.cursor() as cur:
        for sql in stmts:
            sql = sql.replace("{TOKEN}", "'" + token + "'")
            try:
                cur.execute(sql)
                print(f"-- {sql[:80]}")
                if cur.description:
                    for row in cur.fetchmany(30):
                        print(row)
            except psycopg.Error as e:
                print(f"-- {sql[:80]}\nERROR {type(e).__name__}: {str(e).splitlines()[0]}")
                conn.rollback()


if __name__ == "__main__":
    main()
