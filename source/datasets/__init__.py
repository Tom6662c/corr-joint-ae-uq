from __future__ import annotations

"""
Datasets package.

This package aggregates dataset utilities and DataModules that were
originally implemented in `source/datasets.py`.

Implementation lives in sibling modules:
- `source/datasets/common.py`
- `source/datasets/images.py`

They are re-exported here so existing imports like
`from source import datasets; datasets.MNISTDataModule(...)`
continue to work.
"""

from .common import *  # noqa: F401,F403
from .images import *  # noqa: F401,F403
from .distortion import *  # noqa: F401,F403
