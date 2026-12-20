import sys
import importlib.util
import numpy
import numpy._core as core

print("NUMPY:", numpy.__version__)
print("NUMPY FILE:", numpy.__file__)

print("\nNUMPY PACKAGE PATHS:")
for p in numpy.__path__:
    print(p)

print("\nNUMPY CORE PATHS:")
for p in core.__path__:
    print(p)

print("\nSTRING MODULE:")
spec = importlib.util.find_spec("numpy._core.strings")
print(spec.origin if spec else "Not found")

print("\nCOMPILED MODULE:")
from numpy._core import _multiarray_umath
print(_multiarray_umath.__file__)
print("_slice:", hasattr(_multiarray_umath, "_slice"))

print("\nOTHER PACKAGE PATHS:")
for p in sys.path:
    if "pip_prebundle" in p.lower():
        print(p)