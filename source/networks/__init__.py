from __future__ import annotations

"""
Networks package.

This package aggregates network architectures and utilities that were
originally implemented in `source/networks.py`.

Implementation lives in sibling modules:
- `source/networks/utils.py` - Sequential wrapper, context managers, building blocks
- `source/networks/bayesian.py` - Bayesian wrappers, layers, initialization
- `source/networks/cnn.py` - CNN architectures (UNet, ResUNet, ResCNN)

They are re-exported here so existing imports like
`from source import networks; networks.UNet(...)`
continue to work.
"""

from .bayesian import *  # noqa: F401,F403
from .cnn import *  # noqa: F401,F403
from .utils import *  # noqa: F401,F403
