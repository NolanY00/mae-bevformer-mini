import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.training.utils import seed_all, amp_config, make_scheduler, save_checkpoint, load_checkpoint
from src.training.engine import train_epoch


def test_checkpoint_save_resume_exact(model,tmp_path):
    seed_all(21)
    device = torch.device('cpu'); _,_,scaler=amp_config(device,'off')
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    sched=make_scheduler(opt,8,2,.0001,.001)
    x=torch.rand(2,3,32,32)
    def step():
        opt.zero_grad(); loss,_,_=model(x); loss.backward(); opt.step(); sched.step(); return loss.item()
    step()
    path=tmp_path/'last.pt'
    save_checkpoint(path,model,opt,sched,scaler,{'epoch':1})
    expected_random=(random.random(),np.random.rand(),torch.rand(1))
    expected_loss=step()
    expected={k:v.clone() for k,v in model.state_dict().items()}
    expected_lr=opt.param_groups[0]['lr']
    meta=load_checkpoint(path,model,opt,sched,scaler,restore_random=True)
    assert meta['epoch']==1
    assert random.random()==expected_random[0] and np.random.rand()==expected_random[1]
    assert torch.equal(torch.rand(1),expected_random[2])
    assert step()==expected_loss
    assert opt.param_groups[0]['lr']==expected_lr
    for k,v in model.state_dict().items(): torch.testing.assert_close(v,expected[k],rtol=0,atol=0)


def test_gradient_accumulation_tail_matches_large_batches(model):
    import copy
    other=copy.deepcopy(model)
    dataset=torch.rand(5,3,32,32,generator=torch.Generator().manual_seed(7))
    device=torch.device('cpu')
    def run(m,batch,accum):
        opt=torch.optim.SGD(m.parameters(),lr=.001)
        sched=make_scheduler(opt,2,0,.0001,.001)
        mode,dtype,scaler=amp_config(device,'off')
        return train_epoch(m,DataLoader(dataset,batch_size=batch),opt,sched,scaler,device,mode,dtype,accum,100.,123)
    small=run(model,2,2); large=run(other,4,1)
    assert small['optimizer_updates']==large['optimizer_updates']==2
    for a,b in zip(model.parameters(),other.parameters()): torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-7)


def test_visible_mean_baseline_constant_rgb(model):
    from src.evaluation.reconstruction import evaluate
    x = torch.full((2,3,32,32), .25)
    result = evaluate(model, DataLoader(x,batch_size=1), torch.device('cpu'), 42)
    assert result['visible_mean_rgb_baseline_mse'] == 0
    assert result['zero_target_baseline_mse'] == .0625


def test_masked_patch_pearson_affine_invariant():
    from src.evaluation.reconstruction import masked_patch_pearson
    t = torch.rand(2,4,48)
    assert torch.allclose(masked_patch_pearson(3*t+0.5, t), torch.ones(2,4), atol=1e-4)
    assert torch.allclose(masked_patch_pearson(-t, t), -torch.ones(2,4), atol=1e-4)
    assert torch.allclose(masked_patch_pearson(torch.full_like(t,.3), t), torch.zeros(2,4))
