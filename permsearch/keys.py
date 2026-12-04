"""Create the gateway signing key for a local run and give it to the database, printing nothing.

Usage: python -m permsearch.keys [<key file>] <postgres url>   (key file defaults to LOCAL_KEY)
In production the key comes from the deployment's secret store; this is the local stand in. The
file is created with owner only permissions and is never committed.
"""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

# Where the local run keeps its key (the search tool and attack shell read the same file).
LOCAL_KEY = Path("/tmp/erb") / "gateway.key"


def main() -> None:
    """Write a fresh 32 byte key and store it in ps.secrets."""
    import psycopg

    if len(sys.argv) > 2:
        path, url = Path(sys.argv[1]), sys.argv[2]
    else:
        path, url = LOCAL_KEY, sys.argv[1]
    key = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    with psycopg.connect(url) as conn:
        conn.execute(
            "INSERT INTO ps.secrets VALUES ('gateway', %s) "
            "ON CONFLICT (name) DO UPDATE SET value = excluded.value",
            (key,),
        )
    print("gateway key set")


if __name__ == "__main__":
    main()
