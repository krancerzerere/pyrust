"""Entrypoint for `python -m py_rust`."""

import sys
from .compiler.cli import main

if __name__ == "__main__":
    sys.exit(main())
