import pytest
from adaptive_imi.index.lifecycle import PromptLayerLifecycle, PromptLayerPhase, RequestKey


def test_full_prompt_required_and_submission_is_one_shot():
    layer = PromptLayerLifecycle(9)
    layer.append(0, 4)
    with pytest.raises(RuntimeError, match='incomplete'):
        layer.seal()
    with pytest.raises(RuntimeError, match='sealed'):
        layer.submit()
    layer.append(4, 9)
    layer.seal()
    layer.submit()
    with pytest.raises(RuntimeError):
        layer.submit()
    layer.publish()
    assert layer.phase is PromptLayerPhase.READY
    with pytest.raises(RuntimeError):
        layer.append(9, 10)


def test_invalid_chunk_does_not_advance_coverage():
    layer = PromptLayerLifecycle(8)
    layer.append(0, 3)
    for start, end in [(0, 4), (4, 8), (3, 9), (3, 3)]:
        with pytest.raises(ValueError):
            layer.append(start, end)
    assert layer.received_tokens == 3
    layer.fail()
    with pytest.raises(RuntimeError):
        layer.seal()


def test_request_generation_is_part_of_identity():
    assert RequestKey('request', 0) != RequestKey('request', 1)
    with pytest.raises(ValueError):
        RequestKey('', 0)


def test_prompt_store_assembles_chunks_before_seal_and_owns_no_algorithm():
    import torch
    from adaptive_imi.index.prompt_store import PromptLayerStore
    store = PromptLayerStore(2, 7)
    key = torch.arange(28).reshape(1, 7, 1, 4)
    store.append(0, 3, key[:, :3], key[:, :3]+1)
    with pytest.raises(RuntimeError, match='incomplete'):
        store.seal()
    store.append(3, 7, key[:, 3:], key[:, 3:]+1)
    sealed = store.seal()
    torch.testing.assert_close(sealed.key, key)
    torch.testing.assert_close(sealed.value, key+1)
    store.release_inputs()
    assert store.key is None
    torch.testing.assert_close(sealed.key, key)


def test_prompt_store_full_layer_does_not_copy_and_rejects_repeated_write():
    import torch
    from adaptive_imi.index.prompt_store import PromptLayerStore
    store = PromptLayerStore(0, 4)
    key = torch.zeros(1, 4, 1, 2)
    store.append(0, 4, key, key)
    assert store.seal().key.data_ptr() == key.data_ptr()
    with pytest.raises(RuntimeError):
        store.append(0, 4, key, key)
