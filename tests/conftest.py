# tests/conftest.py
import sys, os
ROOT = os.path.dirname(os.path.dirname(__file__))   # project root
SRC  = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
