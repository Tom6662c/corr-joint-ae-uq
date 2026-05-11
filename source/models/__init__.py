from __future__ import annotations

"""
Models package.

This package aggregates model classes and utilities that were
originally implemented in `source/model.py`.

Implementation lives in sibling modules:
- `source/models/factory.py` - Model factory function (get_model)
- `source/models/joint.py` - JointModel class
- `source/models/wrappers.py` - DistributionWrapper and SplitModelWrapper classes

They are re-exported here so existing imports like
`from source import model; model.JointModel(...)`
continue to work.
"""

from .factory import get_model  # noqa: F401
from .joint import JointModel  # noqa: F401
