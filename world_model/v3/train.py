"""V3 state dynamics with matched splits, windows and training budgets."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from models import GRUDynamics, JEPA

def wrap(x):return torch.atan2(torch.sin(x),torch.cos(x))
SCALE=[10.,10.,10.,10.,.1]
class Dynamics(nn.Module):
 def __init__(self,history):
  super().__init__();self.history=history;self.embedding=nn.Embedding(52,16)
  # Per frame: absolute coordinates, sin/cos orientation, pusher relative to object.
  dim=history*8+(history-1)*2+2+2+16
  self.net=nn.Sequential(nn.Linear(dim,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,5))
  self.register_buffer('scale',torch.tensor(SCALE))
 def forward(self,s,a,letter):
  h=self.history;s=s[:,-h:];a=a[:,-h:]
  features=torch.cat([(s[...,:4]-320)/320,torch.sin(s[...,4:5]),torch.cos(s[...,4:5]),(s[...,:2]-s[...,2:4])/320],-1).flatten(1)
  features=torch.cat([features,((a-320)/320).flatten(1),(a[:,-1]-s[:,-1,:2])/320,self.embedding(letter)],-1)
  delta=self.net(features)*self.scale
  return s[:,-1]+delta

def loss(pred,true):
 err=pred-true;err=torch.cat([err[:,:4],wrap(err[:,4:5])],-1)/pred.new_tensor(SCALE)
 return F.mse_loss(err,torch.zeros_like(err))

def load_data(root,device):
 eps=json.loads((root/'episodes.json').read_text())
 s=torch.tensor(np.load(root/'states.npy'),device=device);a=torch.tensor(np.load(root/'actions.npy'),device=device)
 letters=torch.empty(len(s),dtype=torch.long,device=device)
 ids=[]
 for e in eps:
  o,n=e['offset'],e['length'];letters[o:o+n+1]=e['letter_id']
  if e['split']=='train':ids.append(np.arange(o+3,o+n-4,dtype=np.int64))
 starts=torch.tensor(np.concatenate(ids),device=device)
 return eps,s,a,letters,starts

def history_at(s,a,ids):
 offsets=torch.arange(-3,1,device=s.device)
 return s[ids[:,None]+offsets],a[ids[:,None]+offsets]

@torch.no_grad()
def evaluate(model,eps,s,a,letters,split):
 model.eval();cases=[]
 for e in eps:
  if e['split']!=split or e['length']<=3:continue
  if split=='val' and e['slot']!=8:continue
  if split=='train' and e['slot']!=0:continue
  for t in sorted(set([3,max(3,(e['length']-100)//2)])):cases.append((e['offset']+t,e['length']-t))
 ids=torch.tensor([x[0] for x in cases],device=s.device);remaining=torch.tensor([x[1] for x in cases],device=s.device)
 hs,ha=history_at(s,a,ids);initial=hs[:,-1].clone();lid=letters[ids]
 metrics={}
 for step in range(1,101):
  # Clamp array reads at the last recorded action; expired cases are excluded.
  action=a[ids+torch.minimum(torch.full_like(remaining,step-1),remaining-1)]
  ah=torch.cat([ha[:,1:],action[:,None]],1) if step>1 else ha
  pred=model(hs,ah,lid)
  truth=s[ids+torch.minimum(torch.full_like(remaining,step),remaining)]
  if step in [1,10,50,100]:
   valid=remaining>=step
   err=pred-truth;err[:,4]=wrap(err[:,4]);base=initial-truth;base[:,4]=wrap(base[:,4])
   moving=(torch.linalg.vector_norm(truth[:,2:4]-initial[:,2:4],dim=1)>2)|(wrap(truth[:,4]-initial[:,4]).abs()>.03)
   def stats(mask):
    if not mask.any():return {'n':0}
    return {'n':int(mask.sum()),'object_position_px':float(torch.linalg.vector_norm(err[mask,2:4],dim=1).mean()),'object_angle_deg':float(err[mask,4].abs().mean()*180/np.pi),'pusher_position_px':float(torch.linalg.vector_norm(err[mask,:2],dim=1).mean()),'persistence_object_px':float(torch.linalg.vector_norm(base[mask,2:4],dim=1).mean()),'persistence_angle_deg':float(base[mask,4].abs().mean()*180/np.pi)}
   metrics[str(step)]={'all':stats(valid),'moving':stats(valid&moving)}
  hs=torch.cat([hs[:,1:],pred[:,None]],1);ha=ah
 model.train();return metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--history',type=int,choices=[1,4],required=True);p.add_argument('--model',choices=['mlp','gru','jepa'],default='mlp');p.add_argument('--steps',type=int,default=100000);p.add_argument('--batch',type=int,default=1024);p.add_argument('--eval-every',type=int,default=2000);args=p.parse_args()
 args.out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42);torch.set_float32_matmul_precision('high')
 eps,s,a,letters,starts=load_data(args.data,'cuda');model=({'mlp':Dynamics,'gru':GRUDynamics,'jepa':JEPA}[args.model])(args.history).cuda();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5)
 config={**vars(args),'data':str(args.data),'out':str(args.out),'seed':42,'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'inputs':'state first 5 columns only; sin/cos angle; letter identity; prior actions + current action; no target/velocity','split':'slot%10:0-7 train,8 val,9 test; entire trajectories. Periodic val uses slot8; final test all held-out slots.','objective':'one-step scaled state MSE; every fourth update add 0.25 * five-step autoregressive loss; JEPA adds EMA latent prediction, variance and normalized state reconstruction','dt':.05,'selection':'minimum validation horizon50 object_px/10 + angle_deg/10','gpu':torch.cuda.get_device_name(0)}
 (args.out/'config.json').write_text(json.dumps(config,indent=2));best=float('inf');t0=time.monotonic();loss_sum=0;one_sum=0
 # Dedicated sampling generator preserves identical sampled examples across model sizes.
 rng=torch.Generator(device='cuda').manual_seed(123)
 start=0
 checkpoint=args.out/'latest.pt'
 if checkpoint.exists():
  c=torch.load(checkpoint,weights_only=False);model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);start=c['step'];best=c['best'];rng.set_state(c['rng']);torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state(c['cuda_rng'])
 with (args.out/'loss.jsonl').open('a',buffering=1) as log,(args.out/'validation.jsonl').open('a',buffering=1) as val:
  for step in range(start+1,args.steps+1):
   ids=starts[torch.randint(len(starts),(args.batch,),device='cuda',generator=rng)];hs,ha=history_at(s,a,ids);lid=letters[ids]
   pred=model(hs,ha,lid);one=loss(pred,s[ids+1]);total=one;multi=torch.zeros((),device='cuda');auxlog={}
   if args.model=='jepa':
    aux,auxlog=model.auxiliary(hs,ha,lid,s[ids+1]);total=total+aux
   if step%4==0:
    sub=256;rs=hs[:sub];ra=ha[:sub];ri=ids[:sub];rl=lid[:sub]
    for k in range(5):
     if k:ra=torch.cat([ra[:,1:],a[ri+k,None]],1)
     rp=model(rs,ra,rl);multi=multi+loss(rp,s[ri+k+1])/5;rs=torch.cat([rs[:,1:],rp[:,None]],1)
    total=total+.25*multi
   if not torch.isfinite(total):raise RuntimeError(f'Nonfinite training loss step {step}')
   opt.zero_grad(set_to_none=True);total.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();loss_sum+=float(total);one_sum+=float(one)
   if args.model=='jepa':model.update_teacher()
   if step%100==0:
    row={**{k:float(v) for k,v in auxlog.items()},'step':step,'loss_mean100':loss_sum/100,'one_step':one_sum/100,'five_step':float(multi),'seconds':time.monotonic()-t0};loss_sum=0;one_sum=0;log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
   if step%args.eval_every==0 or step==args.steps:
    metrics=evaluate(model,eps,s,a,letters,'val');row={'step':step,'metrics':metrics,'training_metrics':evaluate(model,eps,s,a,letters,'train')};val.write(json.dumps(row)+'\n')
    score=metrics['50']['all']['object_position_px']/10+metrics['50']['all']['object_angle_deg']/10
    if score<best:best=score;torch.save({'model':model.state_dict(),'history':args.history,'architecture':args.model,'step':step,'score':score},args.out/'best.pt')
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'best':best,'rng':rng.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},checkpoint)
    (args.out/'status.json').write_text(json.dumps({'state':'training','step':step,'steps':args.steps,'best_val_score':best}))
 c=torch.load(args.out/'best.pt',weights_only=False);model.load_state_dict(c['model']);test=evaluate(model,eps,s,a,letters,'test')
 (args.out/'test_metrics.json').write_text(json.dumps({'checkpoint_step':c['step'],'metrics':test},indent=2))
 # Fixed held-out examples selected before observing errors. Fully autoregressive after 4 real context frames.
 demos=[]
 for letter,angle in [('T',30),('a',135),('Q',240),('g',105),('M',180),('i',345)]:
  e=next(e for e in eps if e['split']=='test' and e['letter']==letter and e['angle']==angle and e['slot']==9)
  o,n=e['offset'],e['length'];hs=s[o:o+4][None];ha=a[o:o+4][None];predicted=[x.copy() for x in s[o:o+4].cpu().numpy()]
  with torch.no_grad():
   for t in range(3,n):
    if t>3:ha=torch.cat([ha[:,1:],a[o+t][None,None]],1)
    pred=model(hs,ha,letters[o:o+1]);predicted.append(pred[0].cpu().numpy());hs=torch.cat([hs[:,1:],pred[:,None]],1)
  name=f'{letter}_{angle:03d}.npz';np.savez_compressed(args.out/name,truth=s[o:o+n+1].cpu().numpy(),pred=np.asarray(predicted),actions=a[o:o+n].cpu().numpy());demos.append({'file':name,'letter':letter,'angle':angle,'slot':9,'steps':n})
 (args.out/'demos.json').write_text(json.dumps(demos));(args.out/'status.json').write_text(json.dumps({'state':'complete','step':args.steps,'best_checkpoint_step':c['step'],'test_complete':True}))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
