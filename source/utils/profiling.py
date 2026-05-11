from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from io import StringIO
from typing import Any

import line_profiler


@contextmanager
def run_and_profile(
    funcs_list: list[Callable[..., Any]],
    enable: bool = True,
    output_filename: str = "/tmp/profile.txt",
) -> Iterator[None]:
    """Context manager for profiling functions with line_profiler.

    Args:
        funcs_list: List of functions to profile.
        enable: Whether to enable profiling. If False, acts as a no-op.
        output_filename: Path to write profiling results.

    Yields:
        None (context manager).
    """
    if enable and (len(funcs_list) > 0):
        profiler = line_profiler.LineProfiler()
        for func in funcs_list:
            profiler.add_function(func)
        profiler.enable_by_count()
        try:
            yield
        finally:
            with StringIO() as str_stream:
                profiler.print_stats(str_stream)
                string = str_stream.getvalue()
            print(f'Writing profile data to "{output_filename}"')
            with open(output_filename, "w", encoding="utf-8") as fid:
                fid.write(string)
    else:
        yield


import datetime
import time


class Timer:
    """Timer that tracks whether a time interval has elapsed.

    Can be used as a boolean to check if the timer has expired.
    """

    def __init__(self, interval: float | None, reset: bool = True):
        """Initialize timer.

        Args:
            interval: Time interval in seconds. If None, timer never expires.
            reset: Whether to reset timer immediately after initialization.
        """
        self._interval = interval
        if self._interval is None:
            self._end_time = None
        else:
            self._end_time = time.time()

        if reset:
            self.reset()

    def __bool__(self) -> bool:
        """Check if timer has expired.

        Returns:
            True if timer has expired, False otherwise. Always False if
            interval is None.
        """
        if self._end_time is None:
            return False
        else:
            return time.time() > self._end_time

    def __str__(self) -> str:
        """Get string representation of remaining time.

        Returns:
            String representation of remaining time as timedelta, or "----"
            if interval is None.
        """
        if self._end_time is None:
            return "----"
        else:
            timedelta = int(self._end_time - time.time())
            if timedelta >= 0:
                return str(datetime.timedelta(seconds=timedelta))
            else:
                return "-" + str(datetime.timedelta(seconds=-timedelta))

    def reset(self, interval: float | None = None) -> None:
        """Reset timer with optional new interval.

        Args:
            interval: Optional new interval to set. If None, uses existing
                interval.
        """
        if interval is not None:
            self._interval = interval

        if self._interval is None:
            self._end_time = None
        else:
            self._end_time = time.time() + self._interval
