"""Example for full-context Mistral checkpoints with standard Llama-style layers."""
from adaptive_imi.models import ModelRegistry
from adaptive_imi.models.standard_decoder import StandardDecoderAdapter


class DenseMistral(StandardDecoderAdapter):
    model_types = ("mistral",)

    def __init__(self, model, tokenizer=None):
        if getattr(model.config, "sliding_window", None) is not None:
            raise ValueError("dense_mistral requires sliding_window=null")
        super().__init__(model, tokenizer)


def register():
    ModelRegistry.register("mistral")(DenseMistral)
