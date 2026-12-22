"""Llama architecture adapter; shared decoder math lives in standard_decoder."""
from .standard_decoder import StandardDecoderAdapter


class LlamaModelAdapter(StandardDecoderAdapter):
    model_types = ('llama',)
