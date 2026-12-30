"""Compatibility entry point for tools.research.partition_eval."""
import sys

from tools.research import partition_eval as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
