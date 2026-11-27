"""dmgcd — building damage change detection (optical pre-event -> SAR post-event).

The package is split into small, dependency-light modules. ``torch`` is never imported at package
import time so that CPU-only tooling (license checks, preflight, config handling) works without it.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
