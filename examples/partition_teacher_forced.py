"""Compatibility entry point for tools.research.partition_teacher_forced."""
import sys

from tools.research import partition_teacher_forced as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
