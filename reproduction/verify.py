"""Compare two pinned Git trees using a fresh Python process per tree.
Run with python3 -I reproduction/verify.py from the evidence checkout.
"""

import subprocess
import sys
import types
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASE = "6f2fae69dd88e47ca3488dbf5ef19d8379820b73"
FIX = "91617fa6e33901118d987df768b414a85f196782"
BEFORE = "--before" in sys.argv
NAME = "numpy"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def setup(name):
    assert name == NAME
    rev = BASE if BEFORE else FIX
    print("base" if BEFORE else "patch", rev, flush=True)
    import numpy

    print("binary dependencies", name, numpy.__version__)
    raw = git("show", rev + ":numpy/lib/_histograms_impl.py")
    mod = types.ModuleType("numpy.lib._histograms_impl")
    mod.__file__ = "numpy/lib/_histograms_impl.py"
    mod.__package__ = mod.__name__.rsplit(".", 1)[0]
    sys.modules[mod.__name__] = mod
    exec(compile(raw, mod.__file__, "exec"), mod.__dict__)
    return mod


def report(label, outcomes):
    outcomes = list(outcomes)
    misses = sum(not ok for ok in outcomes)
    print(f"{label}: {misses} discrepancies / {len(outcomes)}")
    assert outcomes and (misses > 0 if BEFORE else misses == 0)


def histogram():
    np_hist = setup("numpy").histogram
    import numpy as np

    # Deliberately pass a range, avoiding any dependence on new np.minmax.
    print(
        "2**53 + 1 - 2**53:",
        np_hist([0, 0, 0], bins=1, range=(0, 1), weights=[2**53, 1, -(2**53)])[
            0
        ].tolist(),
    )

    # Exact signed sum, including cancellation in one bin.
    actual = np_hist(
        [0, 0, 0],
        bins=1,
        range=(0, 1),
        weights=np.array([2**53, 1, -(2**53)], dtype=np.int64),
    )[0]
    assert actual.tolist() == ([0] if BEFORE else [1])
    assert float(2**53) + 1 == float(2**53)
    assert 2**53 + 1 - 2**53 == 1

    def cases():
        for typ in (np.int64, np.uint64):
            for exponent in range(50, 63):
                for diff in (-1, 0, 1, 3):
                    a = 2**exponent + diff
                    for tail in (1, 7, 9):
                        for reverse in (False, True):
                            w = [a, tail, (-a if typ == np.int64 else 2), 5, 23]
                            if reverse:
                                w[:3] = reversed(w[:3])
                            h, _ = np_hist(
                                [0, 0, 0, 2, -1],
                                bins=2,
                                range=(0, 2),
                                weights=np.array(w, dtype=typ),
                            )
                            yield h.tolist() == [sum(w[:3]), 5] and h.dtype == typ
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                w = np.array([np.iinfo(typ).max], dtype=typ)
                h, _ = np_hist([0], bins=1, range=(0, 1), weights=w)
                yield h.tolist() == w.tolist()
            for length in (65535, 65536, 65537, 131073):
                w = np.ones(length, dtype=typ)
                w[0] = 2**53
                h, _ = np_hist(np.zeros(length), bins=1, range=(0, 1), weights=w)
                yield h.tolist() == [2**53 + length - 1]
        for typ in (np.float32, np.int32, np.uint32, np.complex128):
            h, _ = np_hist(
                [0, 1, 2], bins=2, range=(0, 2), weights=np.array([1, 2, 3], dtype=typ)
            )
            yield h.tolist() == [1, 5]

    report("NumPy representable sums", cases())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    if len(sys.argv) == 1:
        if git("rev-parse", FIX + "^").decode().strip() != BASE:
            raise RuntimeError("The patch has a different base")
        for flag in ("--before", "--after"):
            with TemporaryDirectory() as work:
                subprocess.run([sys.executable, "-I", __file__, flag, work], check=True)
    elif len(sys.argv) == 3 and sys.argv[1] in ("--before", "--after"):
        histogram()
    else:
        raise SystemExit("Run without arguments")
