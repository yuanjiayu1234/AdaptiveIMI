import pytest
import torch
from examples.partition_tools.attention_objective import retained_mass
from examples.partition_tools.retention_selection import validation_fallback


def test_retention_uses_full_normalizer_and_preserves_generated_tokens():
    scores = torch.tensor([[[0., 0., 0., 0., 0., float('-inf')]]])
    mass, conditional = retained_mass(scores, torch.tensor([[True, False]]), 1, 3)
    assert mass.item() == pytest.approx(.8)
    assert conditional.item() == pytest.approx(.5)
    all_mass, _ = retained_mass(scores, torch.ones(1, 2, dtype=torch.bool), 1, 3)
    assert all_mass.item() == pytest.approx(1.)


def test_fallback_rejects_hidden_length_regression():
    base = [dict(heads={'0': dict(groups=[[0]])})]
    candidate = [dict(heads={'0': dict(groups=[[1]])})]
    rows = [dict(variant=v,layer=0,head=0,document_id='a',length=l,attention_loss=loss)
            for v,l,loss in [('sequential',8,.3),('sequential',32,.3),
                             ('trained',8,.1),('trained',32,.31)]]
    final, decisions = validation_fallback(base,candidate,rows,'attention_loss')
    assert final == base and not decisions[0]['accepted']
    rows[-1]['attention_loss'] = .2
    assert validation_fallback(base,candidate,rows,'attention_loss')[0] == candidate
    with pytest.raises(ValueError,match='unpaired'):
        validation_fallback(base,candidate,rows[:-1],'attention_loss')
