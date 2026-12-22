"""Registry for independently implemented attention backends."""

from dataclasses import dataclass
from typing import Any, Callable, Type


@dataclass(frozen=True)
class BackendSpec:
    factory: Callable[..., Any]
    config_type: Type[Any] | None = None
    accepts_config: bool = True


_RESERVED_BACKENDS: frozenset[str] = frozenset({"full", "adaptive_imi"})
_BACKENDS: dict[str, BackendSpec] = {}


def _validate_backend_name(name: str) -> None:
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("backend name must be a non-empty string without leading/trailing whitespace")


def _register_builtin(
    name: str,
    factory: Callable[..., Any],
    *,
    config_type: Type[Any] | None = None,
    accepts_config: bool = True,
) -> None:
    _BACKENDS[name] = BackendSpec(
        factory=factory,
        config_type=config_type,
        accepts_config=accepts_config,
    )


def register_backend(
    name: str,
    factory: Callable[..., Any],
    config_type: Type[Any] | None = None,
    *,
    accepts_config: bool = True,
) -> None:
    _validate_backend_name(name)
    if not callable(factory):
        raise TypeError("backend factory must be callable")
    if name in _RESERVED_BACKENDS:
        raise ValueError(f"attention backend name is reserved: {name!r}")
    if name in _BACKENDS:
        raise ValueError(f"attention backend already registered: {name!r}")
    _BACKENDS[name] = BackendSpec(
        factory=factory,
        config_type=config_type,
        accepts_config=accepts_config,
    )


def get_backend(name: str) -> BackendSpec:
    try:
        return _BACKENDS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported attention_backend: {name!r}") from exc


def create_backend(name: str, *, config: Any = None, **kwargs: Any) -> Any:
    spec = get_backend(name)
    if config is not None:
        if not spec.accepts_config:
            raise ValueError(f"backend {name!r} does not accept configuration")
        if spec.config_type is not None and not isinstance(config, spec.config_type):
            raise TypeError(f"backend {name!r} expects {spec.config_type.__name__} configuration")
        kwargs["config"] = config
    return spec.factory(**kwargs)


def registered_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def _register_builtins() -> None:
    from .adaptive_imi import AdaptiveIMIAttentionBackend
    from .full import FullAttentionBackend
    from ..config.adaptive_imi import AdaptiveIMIConfig

    if "full" not in _BACKENDS:
        _register_builtin(
            "full",
            lambda **kw: FullAttentionBackend(**kw),
            accepts_config=False,
        )
    if "adaptive_imi" not in _BACKENDS:
        _register_builtin(
            "adaptive_imi",
            lambda *, config=None, **kw: AdaptiveIMIAttentionBackend(
                config or AdaptiveIMIConfig(), **kw
            ),
            config_type=AdaptiveIMIConfig,
            accepts_config=True,
        )


_register_builtins()
