from __future__ import annotations

"""
Utils package.

This package aggregates utility functions and classes that were
originally implemented in `source/utils.py`.

Implementation lives in sibling modules:
- `source/utils/random.py` - Random seed utilities
- `source/utils/profiling.py` - Profiling utilities (run_and_profile, Timer)
- `source/utils/images.py` - Image processing utilities
- `source/utils/tensors.py` - Tensor manipulation utilities (rearrange, unpack, etc.)
- `source/utils/models.py` - Model utilities (NetWrapper, get_last_layer, etc.)
- `source/utils/ddp.py` - DDPManager for distributed training
- `source/utils/slurm.py` - SLURM utilities
- `source/utils/misc.py` - Miscellaneous utilities (StatusMessages, LoopLoader, etc.)

They are re-exported here so existing imports like
`from source import utils; utils.set_random_seed(...)`
continue to work.
"""

from .ddp import DDPManager  # noqa: F401
from .images import *  # noqa: F401,F403
from .misc import *  # noqa: F401,F403
from .models import *  # noqa: F401,F403
from .profiling import *  # noqa: F401,F403
from .random import *  # noqa: F401,F403
from .slurm import *  # noqa: F401,F403
from .tensors import *  # noqa: F401,F403
from . import io  # noqa: F401
