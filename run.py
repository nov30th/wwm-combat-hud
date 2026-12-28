"""Start point for the packaged program."""

import multiprocessing
import sys

from wwmhud.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
