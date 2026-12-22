from dataclasses import replace
from math import prod
from types import SimpleNamespace
import pytest
from adaptive_imi.index.partition import choose_k_values
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache


@pytest.mark.parametrize('tokens,expected', [(1,1),(16,1),(17,2),(4096,256),(8110,576),(16316,1296)])
def test_adaptive_balanced_k(tokens,expected):
    values=choose_k_values({},token_count=tokens,target_cluster_size=16,policy="adaptive")
    assert len(values)==8 and prod(values)==expected
    assert min(values)>0 and max(values)-min(values)<=1


def test_defaults_and_explicit_partition_k():
    assert choose_k_values({},token_count=8110,target_cluster_size=16)==(3,)*8
    assert choose_k_values({'k_values':[2]*8},token_count=8110,target_cluster_size=16,policy="adaptive")== (2,)*8


@pytest.mark.parametrize('kwargs',[dict(cache_pages=0),dict(cache_pages=1.5),dict(cache_pages=True),dict(k_policy='x'),dict(candidate_mode='x')])
def test_reject_invalid_options(kwargs):
    with pytest.raises(ValueError):AdaptiveIMIConfig(**kwargs).validate()


def test_candidate_modes_share_one_calculation():
    index=SimpleNamespace(cluster_sizes=SimpleNamespace(shape=(8,577)))
    owner=SimpleNamespace(imi_config=AdaptiveIMIConfig(candidate_mode='all',cache_pages=1312))
    assert AdaptiveIMIKVCache._candidate_count(owner,index)==576
    owner.imi_config=replace(owner.imi_config,candidate_mode='legacy')
    assert AdaptiveIMIKVCache._candidate_count(owner,index)==58
