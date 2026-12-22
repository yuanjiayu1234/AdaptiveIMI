import pytest
import torch
from adaptive_imi.kernels.native import load_hard_budget


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_device_counts_copy_append_continuous(dtype):
    module=load_hard_budget()
    recent=torch.full((3,65,1,128),-3,device="cuda",dtype=dtype)
    values=torch.full_like(recent,-4)
    counts=torch.zeros(3,device="cuda",dtype=torch.int32)
    history=[]
    for step in range(65):
        starts=[0,3,7]
        lengths=torch.tensor(starts,device="cuda",dtype=torch.int32)
        ek=torch.full((3,72,1,128),-5,device="cuda",dtype=dtype)
        ev=torch.full_like(ek,-6)
        module.recent_device(recent,values,ek,ev,counts,lengths,False)
        assert lengths.tolist()==[x+step for x in starts]
        for row,start in enumerate(starts):
            if step:
                expected=torch.cat(history,dim=1)
                torch.testing.assert_close(ek[row,start:start+step],expected[row],rtol=0,atol=0)
                torch.testing.assert_close(ev[row,start:start+step],-expected[row],rtol=0,atol=0)
            assert (ek[row,:start]==-5).all()
            assert (ek[row,start+step:]==-5).all()
        current=torch.full((3,1,1,128),step+1,device="cuda",dtype=dtype)
        module.recent_device(current,-current,recent,values,counts,lengths,True)
        history.append(current)
        assert counts.tolist()==[step+1]*3
        assert lengths.tolist()==[x+step for x in starts]
    torch.testing.assert_close(recent,torch.cat(history,dim=1),rtol=0,atol=0)
