import pytest
from adaptive_imi.models.capabilities import PayloadKind, PayloadSpec, ModelCapabilities


def test_reserved_mla_is_rejected_not_reinterpreted_as_kv():
    with pytest.raises(NotImplementedError, match='MLA'):
        PayloadSpec(PayloadKind.MLA_LATENT, 1, 128, 128).require_explicit_kv()


def test_explicit_payload_does_not_imply_dynamic_or_chunked_support():
    capability = ModelCapabilities(PayloadSpec(PayloadKind.EXPLICIT_KV, 8, 128, 128))
    capability.payload.require_explicit_kv()
    assert not capability.chunked_prefill and not capability.ragged_batch and not capability.dynamic_batch
    with pytest.raises(NotImplementedError):
        PayloadSpec(PayloadKind.EXPLICIT_KV, 8, 128, 64).require_explicit_kv()
