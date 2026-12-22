"""Explicit Qwen3 YaRN configuration shared by calibration and inference."""
import copy
import math


def qwen3_yarn_config(config, *, factor=4.0, original_max_position_embeddings=32768):
    """Return a new config; never alter a checkpoint or silently extend requests.

    Use with ``LLM(model=path, config=qwen3_yarn_config(AutoConfig.from_pretrained(path)))``.
    Static YaRN applies at every length, including short calibration prompts.
    """
    if config.model_type != 'qwen3':
        raise ValueError('qwen3_yarn_config requires a dense Qwen3 configuration')
    if not math.isfinite(factor) or factor <= 1 or type(original_max_position_embeddings) is not int or original_max_position_embeddings < 1:
        raise ValueError('YaRN requires finite factor > 1 and positive original context')
    result = copy.deepcopy(config)
    theta = getattr(config, 'rope_theta', None)
    existing = getattr(config, 'rope_parameters', None) or getattr(config, 'rope_scaling', None) or {}
    theta = existing.get('rope_theta', theta)
    if theta is None:
        raise ValueError('checkpoint must declare rope_theta')
    params = dict(rope_type='yarn', factor=float(factor),
                  original_max_position_embeddings=original_max_position_embeddings)
    result.max_position_embeddings = int(factor * original_max_position_embeddings)
    # Transformers 5 uses rope_parameters; 4.x uses rope_scaling.
    if hasattr(config, 'rope_parameters'):
        result.rope_parameters = dict(params, rope_theta=float(theta))
    else:
        result.rope_scaling = params
    return result
