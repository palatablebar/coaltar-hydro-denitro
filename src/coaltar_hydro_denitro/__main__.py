"""Module execution hook for `python3 -m coaltar_hydro_denitro`."""

from __future__ import annotations

import sys

from .cli import main


def _entrypoint() -> None:
    """Invoke CLI main and exit with its POSIX return code."""
    raise SystemExit(main(sys.argv[1:]))


if __name__ == "__main__":
    _entrypoint()
