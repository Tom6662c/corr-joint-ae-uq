from __future__ import annotations

import datetime
import os


def get_slurm_job_id() -> str | None:
    """Get SLURM job ID from environment.

    Returns:
        Job ID string or None if not running under SLURM.
    """
    return os.environ.get("SLURM_JOB_ID", None)


def get_slurm_job_name() -> str | None:
    """Get SLURM job name from environment.

    Returns:
        Job name string or None if not running under SLURM.
    """
    return os.environ.get("SLURM_JOB_NAME", None)


def is_slurm_job() -> bool:
    """Check if running under SLURM.

    Returns:
        True if SLURM_JOB_ID environment variable is set, False otherwise.
    """
    return get_slurm_job_id() is not None


def get_slurm_remaining_time(
    slurm_job_id: str | None = None,
) -> datetime.timedelta | None:
    """Get remaining time for SLURM job.

    Queries SLURM for remaining time using squeue command.

    Args:
        slurm_job_id: Job ID to query. If None, uses current job ID.

    Returns:
        Timedelta object with remaining time, or None if unavailable.
    """
    slurm_job_id = slurm_job_id or get_slurm_job_id()
    if slurm_job_id is None:
        return None

    result = os.popen(f"squeue -h -j {slurm_job_id} -O TimeLeft").read().strip()

    if result:
        days, hours, minutes, seconds = 0, 0, 0, 0
        parts = result.split("-")
        *optional_days, time_part = parts
        *optional_hours, minutes, seconds = (int(s) for s in time_part.split(":"))

        days = int(optional_days[0]) if optional_days else 0
        hours = optional_hours[0] if optional_hours else 0

        return datetime.timedelta(
            days=days, hours=hours, minutes=minutes, seconds=seconds
        )
    return None
