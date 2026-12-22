"""Model adapter registration and automatic selection."""

from typing import Any, Callable, Type


class ModelRegistry:
    """Maps model metadata to architecture-specific adapters."""

    _adapters: dict[str, Type[Any]] = {}

    @classmethod
    def register(cls, *model_types: str) -> Callable[[Type[Any]], Type[Any]]:
        """Decorator used by built-in and third-party model adapters."""
        def decorator(adapter_cls: Type[Any]) -> Type[Any]:
            # TODO: Validate the adapter contract before registration.
            for model_type in model_types:
                cls._adapters[model_type] = adapter_cls
            return adapter_cls

        return decorator

    @classmethod
    def names(cls):
        return tuple(sorted({'llama', 'qwen2', 'qwen3'} | cls._adapters.keys()))

    @classmethod
    def from_pretrained(cls, model: str, **kwargs: Any) -> Any:
        """Load a model adapter from a local path or model identifier."""
        from transformers import AutoConfig

        from .llama import LlamaModelAdapter
        from .qwen import QwenModelAdapter

        config = AutoConfig.from_pretrained(
            model,
            local_files_only=kwargs.get("local_files_only", False),
        )
        if config.model_type in {'llama', 'qwen2', 'qwen3'} and config.model_type not in cls._adapters:
            if getattr(config, 'quantization_config', None):
                raise NotImplementedError('quantized checkpoints need a dedicated model adapter')
            if getattr(config, 'use_sliding_window', False) or 'sliding_attention' in (getattr(config, 'layer_types', None) or []):
                raise NotImplementedError('sliding-window layers require a window-aware backend')
        adapter_cls = cls._adapters.get(config.model_type)
        if adapter_cls is None:
            adapter_cls = {'llama': LlamaModelAdapter, 'qwen2': QwenModelAdapter,
                           'qwen3': QwenModelAdapter}.get(config.model_type)
            if adapter_cls is None:
                raise ValueError(f"unsupported model_type: {config.model_type!r}; available: {cls.names()}")
        return adapter_cls.from_pretrained(model, **kwargs)
