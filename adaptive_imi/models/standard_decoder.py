"""Shared explicit-KV, sequential-residual decoder implementation."""

from typing import Any

import torch

from ..config.model import ModelConfig


class StandardDecoderAdapter:
    """Shared math only; subclasses declare architecture and Q/K normalization."""

    model_types = ()

    def __init__(self, model: Any, tokenizer: Any = None) -> None:
        config = model.config
        if config.model_type not in self.model_types:
            raise ValueError(f"unsupported model_type for {type(self).__name__}: {config.model_type!r}")
        from importlib import import_module
        apply_rotary_pos_emb = import_module(
            f"transformers.models.{config.model_type}.modeling_{config.model_type}"
        ).apply_rotary_pos_emb
        if getattr(config, "hidden_act", "silu") != "silu":
            raise ValueError("StandardDecoderAdapter currently supports SiLU MLPs only")
        if getattr(config, 'use_sliding_window', False) or 'sliding_attention' in (getattr(config, 'layer_types', None) or []):
            raise NotImplementedError('sliding-window layers require a window-aware backend')
        if getattr(config, 'quantization_config', None):
            raise NotImplementedError('quantized checkpoints need a dedicated model adapter')
        config_data = config.to_dict()
        rope_parameters = config_data.get("rope_parameters") or {}
        rope_theta = config_data.get("rope_theta", rope_parameters.get("rope_theta"))
        self.model = model.eval()
        self.tokenizer = tokenizer
        self._apply_rotary_pos_emb = apply_rotary_pos_emb
        self.config = ModelConfig(
            model_type=config.model_type,
            num_layers=config.num_hidden_layers,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
            vocab_size=config.vocab_size,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=rope_theta,
        )

    @property
    def capabilities(self):
        from .capabilities import ModelCapabilities
        from dataclasses import replace
        rope_type = getattr(self.model.model.rotary_emb, 'rope_type', 'default')
        graph_decode = 'dynamic' not in rope_type and rope_type != 'longrope'
        return replace(ModelCapabilities.from_legacy_config(self.config),
                       chunked_prefill=True, graph_decode=graph_decode)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        tokenizer: Any = None,
        dtype: str = "auto",
        device: str = "cuda",
        **kwargs: Any,
    ) -> "StandardDecoderAdapter":
        from transformers import AutoTokenizer, AutoModelForCausalLM

        if tokenizer is None or isinstance(tokenizer, str):
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer or model_path,
                local_files_only=kwargs.get("local_files_only", False),
            )
        weights = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, **kwargs,
        ).to(device)
        return cls(weights, tokenizer=tokenizer)

    @property
    def device(self) -> torch.device:
        return self.model.model.embed_tokens.weight.device

    def encode_rows(self, prompts: list[str]) -> list[list[int]]:
        if self.tokenizer is None:
            raise RuntimeError("StandardDecoderAdapter.encode requires a tokenizer")
        return [self.tokenizer.encode(prompt, add_special_tokens=True) for prompt in prompts]

    def encode(self, prompts: list[str]) -> torch.Tensor:
        encoded = self.encode_rows(prompts)
        if not encoded or len({len(ids) for ids in encoded}) != 1:
            raise ValueError("StandardDecoderAdapter currently requires equal-length prompts")
        return torch.tensor(encoded, dtype=torch.long, device=self.device)

    def decode(self, token_ids: torch.Tensor) -> list[str]:
        if self.tokenizer is None:
            raise RuntimeError("StandardDecoderAdapter.decode requires a tokenizer")
        return self.tokenizer.batch_decode(token_ids.detach().cpu().tolist(), skip_special_tokens=True)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.model.embed_tokens(input_ids)

    def layer_forward(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attention: Any,
        *,
        prefill: bool,
    ) -> torch.Tensor:
        layer = self.model.model.layers[layer_idx]
        batch, tokens, _ = hidden_states.shape
        normalized = layer.input_layernorm(hidden_states)
        attn = layer.self_attn
        query = attn.q_proj(normalized).view(batch, tokens, -1, self.config.head_dim)
        key = attn.k_proj(normalized).view(batch, tokens, -1, self.config.head_dim)
        value = attn.v_proj(normalized).view(batch, tokens, -1, self.config.head_dim)
        query, key = self.normalize_qk(attn, query, key)
        cos, sin = self.model.model.rotary_emb(normalized, positions)
        query, key = self._apply_rotary_pos_emb(
            query.transpose(1, 2), key.transpose(1, 2), cos, sin
        )
        attended = attention(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value,
            layer_idx=layer_idx,
            prefill=prefill,
        )
        hidden_states = hidden_states + attn.o_proj(attended.reshape(batch, tokens, -1))
        return hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))

    def normalize_qk(self, attention, query, key):
        return query, key

    def final_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = self.model.model.norm(hidden_states[:, -1:])
        return self.model.lm_head(normalized).float()

    def sample(self, logits: torch.Tensor, sampling_params: Any) -> torch.Tensor:
        if sampling_params.temperature != 0:
            raise NotImplementedError("StandardDecoderAdapter currently supports greedy sampling only")
        return logits.argmax(dim=-1)
