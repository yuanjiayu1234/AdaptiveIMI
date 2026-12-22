"""Model adapter contracts and architecture registry."""
from .base import ModelAdapter
from .registry import ModelRegistry
from .llama import LlamaModelAdapter
from .qwen import QwenModelAdapter

__all__ = ['ModelAdapter', 'ModelRegistry', 'LlamaModelAdapter', 'QwenModelAdapter']
