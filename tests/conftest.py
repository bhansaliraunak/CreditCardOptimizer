"""
Ensure tests import ``credit_optimizer`` from this working tree.

The environment ships an editable install (``credit_optimizer.pth``) that may
point at a different checkout of the repo. Prepend this repo's ``src`` to
``sys.path`` so ``import credit_optimizer`` resolves to the code under test
here rather than the installed copy.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))
