import os, sys
_root = os.path.dirname(os.path.abspath(__file__))
for _p in (_root, os.path.join(_root, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
