"""State-only comparators. JEPA-inspired adaptation, not a V-JEPA reproduction."""
import copy
import torch
from torch import nn
import torch.nn.functional as F

def state_features(s):
 return torch.cat([(s[...,:4]-320)/320,torch.sin(s[...,4:5]),torch.cos(s[...,4:5]),(s[...,:2]-s[...,2:4])/320],-1)
def mlp(i,o,width=256):return nn.Sequential(nn.Linear(i,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,o))
class GRUDynamics(nn.Module):
 def __init__(self,history=4):
  super().__init__();self.history=history;self.embedding=nn.Embedding(52,16);self.gru=nn.GRU(10,128,batch_first=True);self.head=mlp(128+16+2,5,256);self.register_buffer('scale',torch.tensor([10.,10.,10.,10.,.1]))
 def forward(self,s,a,letter):
  s=s[:,-self.history:];a=a[:,-self.history:];f=torch.cat([state_features(s),(a-320)/320],-1);_,h=self.gru(f)
  return s[:,-1]+self.head(torch.cat([h[-1],self.embedding(letter),(a[:,-1]-s[:,-1,:2])/320],-1))*self.scale
class JEPA(nn.Module):
 def __init__(self,history=4):
  super().__init__();self.history=history;self.embedding=nn.Embedding(52,16)
  self.encoder=mlp(history*8+16,128);self.teacher=copy.deepcopy(self.encoder).requires_grad_(False)
  self.predictor=mlp(128+history*2+2+16,128);self.decoder=mlp(128,6);self.transition_head=mlp(256,5);self.register_buffer('scale',torch.tensor([10.,10.,10.,10.,.1]))
 def encode(self,s,letter,teacher=False):
  f=torch.cat([state_features(s[:,-self.history:]).flatten(1),self.embedding(letter)],-1)
  return (self.teacher if teacher else self.encoder)(f)
 def latent(self,s,a,letter):
  z=self.encode(s,letter);p=self.predictor(torch.cat([z,((a[:,-self.history:]-320)/320).flatten(1),(a[:,-1]-s[:,-1,:2])/320,self.embedding(letter)],-1));return z,z+p
 def decode(self,z):
  d=self.decoder(z);return torch.cat([d[:,:4]*320+320,torch.atan2(d[:,4:5],d[:,5:6])],-1)
 def forward(self,s,a,letter):
  z,p=self.latent(s,a,letter);return s[:,-1]+self.transition_head(torch.cat([z,p-z],-1))*self.scale
 def auxiliary(self,s,a,letter,true):
  z,p=self.latent(s,a,letter);future=torch.cat([s[:,1:],true[:,None]],1)
  with torch.no_grad():target=self.encode(future,letter,teacher=True)
  latent=F.mse_loss(p,target)
  # Variance regularization and state reconstruction anchor prevent constant latents.
  variance=F.relu(1-torch.sqrt(z.var(0,unbiased=False)+1e-4)).mean()
  now=self.decoder(z);nxt=self.decoder(p)
  def coords(x):return torch.cat([(x[:,:4]-320)/320,torch.sin(x[:,4:5]),torch.cos(x[:,4:5])],-1)
  anchor=F.mse_loss(now,coords(s[:,-1]))+F.mse_loss(nxt,coords(true))
  return latent+.1*variance+anchor,{'latent':latent.detach(),'variance':variance.detach(),'anchor':anchor.detach(),'latent_std':z.std(0,unbiased=False).mean().detach()}
 @torch.no_grad()
 def update_teacher(self):
  for t,p in zip(self.teacher.parameters(),self.encoder.parameters()):t.lerp_(p,.004)
