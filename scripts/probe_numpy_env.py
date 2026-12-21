import sys, site, os, traceback

print("\n========== PYTHON ENVIRONMENT ==========")
print("Executable:", sys.executable)
print("Python:", sys.version)
print("User site enabled:", site.ENABLE_USER_SITE)
print("User site directory:", site.getusersitepackages())

bad = os.path.normcase(os.path.join(
    os.environ.get("APPDATA", ""),
    "Python", "Python312", "site-packages"
))

print("\nUser site present in sys.path:",
      any(os.path.normcase(os.path.realpath(p or os.getcwd())) == os.path.normcase(os.path.realpath(bad))
          for p in sys.path))

print("\n========== NUMPY TEST ==========")
try:
    import numpy
    print("NUMPY OK")
    print("Version:", numpy.__version__)
    print("Path:", numpy.__file__)
except Exception:
    traceback.print_exc()

print("\n========== SCIPY TEST ==========")
try:
    import scipy
    from scipy.spatial.transform import Rotation
    print("SCIPY OK")
    print("Version:", scipy.__version__)
    print("Path:", scipy.__file__)
    print("ROTATION OK")
except Exception:
    traceback.print_exc()

print("\n========== END TEST ==========")