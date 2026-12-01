"""Function to run VAMPIRE."""

from __future__ import annotations

import logging
import shlex
import subprocess
from os.path import expandvars

from atomate2 import SETTINGS

STDOUT_FILE = "std_out.log"
STDERR_FILE = "std_err.log"

logger = logging.getLogger(__name__)


def run_vampire(vampire_cmd: str = SETTINGS.VAMPIRE_CMD) -> None:
    """Run VAMPIRE on the inputs in the current directory.

    Its stdout and stderr go to STDOUT_FILE and STDERR_FILE there.

    Parameters
    ----------
    vampire_cmd : str
        Command to run VAMPIRE.

    Raises
    ------
    subprocess.CalledProcessError
        If VAMPIRE exits with a non-zero return code.
    """
    vampire_cmd = expandvars(vampire_cmd)
    logger.info(f"Running command: {vampire_cmd}")
    with open(STDOUT_FILE, "w") as stdout, open(STDERR_FILE, "w") as stderr:
        subprocess.run(
            shlex.split(vampire_cmd), stdout=stdout, stderr=stderr, check=True
        )
