
import numpy as np
import traceback

print("NumPy:", np.__version__)

def test(name, function):
    print(f"\nTesting: {name}")
    try:
        function()
        print("RESULT: PASS")
    except Exception as error:
        print("RESULT: FAIL")
        print("ERROR:", repr(error))
        traceback.print_exc(limit=3)

test(
    "NumPy strings",
    lambda: __import__("numpy._core.strings")
)

test(
    "NumPy char",
    lambda: __import__("numpy.char")
)

test(
    "SciPy Rotation",
    lambda: __import__(
        "scipy.spatial.transform",
        fromlist=["Rotation"]
    )
)

print("\nDIAGNOSTIC FINISHED")
