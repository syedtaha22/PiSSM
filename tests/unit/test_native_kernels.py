"""
Compiled checks of the integer dot-product kernels.

Builds engine/tests/dot_kernels_test.cpp in several configurations and runs it: the host's
own kernel set and the generic C fallback everywhere. On aarch64 it also builds the NEON
kernels for a CPU without the dot-product instruction. On other hosts it runs both NEON
variants through an intrinsics emulation.
"""

import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from inference import native

ENGINE = Path(__file__).resolve().parent.parent.parent / "engine"

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="no C++ compiler")

CONFIGS = {
    "host": ["-march=native"],
    "generic": ["-march=native", "-DPISSM_DOT_FORCE_GENERIC"],
}

if platform.machine() in ("aarch64", "arm64"):
    # The host configuration runs the NEON kernels of this CPU. This one also runs
    # the kernels used by CPUs without the dot-product instruction.
    CONFIGS["neon-baseline"] = ["-march=armv8-a"]
else:
    CONFIGS["neon-emulated"] = ["-DPISSM_DOT_FORCE_NEON"]
    CONFIGS["neon-dotprod-emulated"] = [
        "-march=native",
        "-DPISSM_DOT_FORCE_NEON",
        "-D__ARM_FEATURE_DOTPROD",
    ]


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_dot_kernels_match_reference(tmp_path, name):
    """
    Every kernel set agrees with the portable reference and with itself.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Scratch directory for the test binary.
    name : str
        Configuration key.
    """
    binary = tmp_path / "dot_test"
    build = subprocess.run(
        [
            "c++",
            "-std=gnu++17",
            "-O3",
            "-Wno-psabi",
            f"-I{ENGINE / 'src'}",
            f"-I{ENGINE / 'include'}",
            f"-I{ENGINE / 'tests'}",
            *CONFIGS[name],
            str(ENGINE / "tests" / "dot_kernels_test.cpp"),
            "-o",
            str(binary),
            "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)

    assert run.returncode == 0, run.stdout
    assert "all checks passed" in run.stdout


def test_engine_id_names_the_abi_and_the_sources():
    """
    The engine identity starts with the ABI version and is stable within a process.
    """
    ident = native.engine_id()

    assert ident.startswith(f"{native.ABI_VERSION}-")
    assert ident == native.engine_id()
