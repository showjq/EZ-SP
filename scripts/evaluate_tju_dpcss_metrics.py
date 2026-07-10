#!/usr/bin/env python
import pyrootutils

pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "README.md"],
    pythonpath=True,
    dotenv=True)

from src.metrics.tju_dpcss import main


if __name__ == "__main__":
    main()
