"""Keep old module imports and command targets valid across the directory move."""
import importlib
import pytest


@pytest.mark.parametrize("name", [
    "partition_data", "partition_eval", "partition_checkpoint_eval", "partition_train",
    "partition_multistart_train", "partition_constrained_train", "partition_teacher_forced",
    "quality_eval",
])
def test_legacy_module_is_the_same_implementation(name):
    new = importlib.import_module("tools.research." + name)
    assert importlib.import_module("examples." + name) is new
    assert callable(new.main)
