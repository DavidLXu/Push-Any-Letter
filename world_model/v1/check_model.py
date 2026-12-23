import torch
from train import Dynamics,history_at,loss,evaluate
# Verify single-frame model cannot see historical states/actions, but history model can.
torch.manual_seed(7)
s=torch.randn(16,4,5,device='cuda');s[:,:,:4]=s[:,:,:4]*20+320
a=torch.randn(16,4,2,device='cuda')*20+320;l=torch.arange(16,device='cuda')
for h in [1,4]:
 m=Dynamics(h).cuda();y=m(s,a,l);assert y.shape==(16,5) and torch.isfinite(y).all()
 alt=s.clone();alt[:,:-1,:4]+=100;aa=a.clone();aa[:,:-1]-=80
 if h==1:assert torch.equal(y,m(alt,aa,l))
 else:assert not torch.equal(y,m(alt,aa,l))
 shifted=s.clone();shifted[:,:,4]+=2*torch.pi
 z=m(shifted,a,l)
 assert torch.allclose(y[:,:4],z[:,:4],atol=1e-4)
 assert loss(y,y).item()==0
 loss(y,s[:,-1]).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
print('PASS: h1 history isolation; h4 history dependence; angle periodicity; finite outputs/gradients',flush=True)
