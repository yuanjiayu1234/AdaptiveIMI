"""Compatibility entry point for tools.research.quality_eval."""
import sys

from tools.research import quality_eval as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
