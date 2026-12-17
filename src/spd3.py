"""Small SPD kernels for the two joint-model implementations.

Use the same BLAS/LAPACK provider in both algorithms. NumPy wheels on Apple
Silicon use Accelerate, whereas SciPy wheels may bundle another LAPACK.
The legacy Apple Fortran entry points take 32-bit dimensions. On other
platforms all three operations use SciPy.
"""

import ctypes as ct
import platform
from os import environ

import numpy as np
from scipy import linalg as la

lib = None
if platform.system() == "Darwin" and environ.get("MATH671_LAPACK", "native") == "native":
    try:
        lib = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        ints = ct.POINTER(ct.c_int)
        mat = np.ctypeslib.ndpointer(
            dtype=np.float64, flags=("F_CONTIGUOUS", "WRITEABLE", "ALIGNED")
        )
        for fn in [lib.dpotrf_, lib.dpotri_]:
            fn.restype = None
            fn.argtypes = [ct.c_char_p, ints, mat, ints, ints]
        lib.dpotrs_.restype = None
        lib.dpotrs_.argtypes = [ct.c_char_p, ints, ints, mat, ints, mat, ints, ints]
    except (OSError, AttributeError):
        lib = None


def _call(fn, x):
    n = ct.c_int(x.shape[0])
    info = ct.c_int(0)
    assert x.ndim == 2 and x.shape[0] == x.shape[1] and 0 < x.shape[0] < 2**31
    fn(b"U", ct.byref(n), x, ct.byref(n), ct.byref(info))
    if info.value:
        raise la.LinAlgError("LAPACK failed, info=" + str(info.value))


def chol(x, overwrite=False):
    if lib is None:
        return la.cho_factor(x, overwrite_a=overwrite, check_finite=False)
    a = x if overwrite and x.flags.f_contiguous else np.array(x, dtype=float, order="F")
    _call(lib.dpotrf_, a)
    return a, False


def solve(c, b):
    if lib is None:
        return la.cho_solve(c, b, check_finite=False)
    a = c[0]
    assert not c[1] and b.shape[0] == a.shape[0] and b.ndim in (1, 2)
    x = np.array(b, dtype=float, order="F")
    n = ct.c_int(a.shape[0])
    nr = ct.c_int(1 if x.ndim == 1 else x.shape[1])
    info = ct.c_int(0)
    lib.dpotrs_(b"U", ct.byref(n), ct.byref(nr), a, ct.byref(n), x, ct.byref(n), ct.byref(info))
    if info.value:
        raise la.LinAlgError("dpotrs failed")
    return x


def invert(c, overwrite=False):
    if lib is None:
        a, info = la.lapack.dpotri(c[0], lower=0, overwrite_c=overwrite)
        if info:
            raise la.LinAlgError("dpotri failed")
    else:
        a = c[0] if overwrite else c[0].copy(order="F")
        _call(lib.dpotri_, a)
    # LAPACK fills just one triangle.
    return np.triu(a) + np.triu(a, 1).T
