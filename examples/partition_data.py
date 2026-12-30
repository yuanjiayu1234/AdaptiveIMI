"""Compatibility entry point for tools.research.partition_data."""
import sys

from tools.research import partition_data as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
