"""Load explicitly trusted registration modules in the parent and spawned replicas."""
from importlib import import_module
import os
from threading import RLock

_loaded = {}
_lock = RLock()


def load_plugins(*modules: str) -> tuple[str, ...]:
    """Call register() once per module per process and return the active module names.

    ADAPTIVE_IMI_PLUGINS is a comma-separated list of trusted import names.
    No plugin is inferred from model metadata, run JSON or dataset contents.
    """
    from .benchmarks import DatasetRegistry
    from .models import ModelRegistry

    env = os.environ.get("ADAPTIVE_IMI_PLUGINS", "")
    names = [s.strip() for s in env.split(",") if s.strip()] + list(modules)
    with _lock:
        for name in names:
            if not isinstance(name, str) or not all(p.isidentifier() for p in name.split(".")):
                raise ValueError(f"expected a plugin module name, got {name!r}")
            if name in _loaded:
                continue
            models = ModelRegistry._adapters.copy()
            datasets = DatasetRegistry._custom.copy()
            reserved = set(ModelRegistry.names())
            try:
                plugin = import_module(name)
                hook = getattr(plugin, "register", None)
                if not callable(hook):
                    raise ValueError("expected register()")
                hook()
                for key in reserved:
                    if ModelRegistry._adapters.get(key) is not models.get(key):
                        raise ValueError(f"model already registered: {key}")
                for key, adapter in ModelRegistry._adapters.items():
                    if key not in models and (not key or not callable(getattr(adapter, "from_pretrained", None))):
                        raise ValueError(f"invalid model adapter: {key}")
                if models == ModelRegistry._adapters and datasets == DatasetRegistry._custom:
                    raise ValueError("register() did not add a model or dataset")
            except Exception as exc:
                for target, snapshot in ((ModelRegistry._adapters, models), (DatasetRegistry._custom, datasets)):
                    target.clear()
                    target.update(snapshot)
                raise ValueError(f"cannot load plugin {name!r}: {exc}") from exc
            _loaded[name] = None
        return tuple(_loaded)
