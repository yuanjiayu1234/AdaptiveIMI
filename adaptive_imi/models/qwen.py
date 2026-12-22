"""Explicit-KV Qwen2 and Qwen3 dense decoder adapters."""
from .standard_decoder import StandardDecoderAdapter


class QwenModelAdapter(StandardDecoderAdapter):
    model_types = ('qwen2', 'qwen3')

    def normalize_qk(self, attention, query, key):
        if self.config.model_type == 'qwen3':
            return attention.q_norm(query), attention.k_norm(key)
        return query, key
