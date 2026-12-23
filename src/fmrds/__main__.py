"""`python -m fmrds` opens the radio window. Other commands still work."""

import sys

from .cli import main

main(sys.argv[1:] or ["gui"])
