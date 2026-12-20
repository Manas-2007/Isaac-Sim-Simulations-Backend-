import sys

print("PYTHON:", sys.executable)

import numpy as np

print("NUMPY VERSION:", np.__version__)
print("NUMPY PATH:", np.__file__)

import numpy._core.umath as umath

print("UMATH PATH:", umath.__file__)
print("_slice AVAILABLE:", hasattr(umath, "_slice"))

try:
    from numpy._core.umath import _slice
    print("SLICE IMPORT: SUCCESS")
except Exception as e:
    print("SLICE IMPORT:", repr(e))

try:
    import scipy
    print("SCIPY VERSION:", scipy.__version__)
    print("SCIPY PATH:", scipy.__file__)
except Exception as e:
    print("SCIPY IMPORT:", repr(e))

print("\nDIAGNOSTIC COMPLETE")