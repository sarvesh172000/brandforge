#!/usr/bin/env python
"""`make report` / `make resume-numbers` entry point.

The implementation is in `brandforge.report.build`, so that it can be tested
like every other module. This file stays because the Makefile and docs/05 name
it, and because the path is in the muscle memory of anyone following docs/01.

    python scripts/make_report.py              # RESULTS.md, README table, galleries, WRITEUP.md
    python scripts/make_report.py --resume     # resume placeholders only
"""
from brandforge.report.build import main

if __name__ == "__main__":
    raise SystemExit(main())
