"""Render losses, rollout errors and two truth/prediction side-by-side videos."""
import json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent;out=root/'results';out.mkdir(exist_ok=True)
glyphs=json.loads((root/'glyphs.json').read_text())
colors={'mlp1':'#657c87','mlp4':'#e7783e','gru4':'#498c79','jepa4':'#8663aa'}
labels={'mlp1':'MLP / 1 frame','mlp4':'MLP / 4 frames','gru4':'GRU / 4 frames','jepa4':'State JEPA / 4 frames'}
fig,ax=plt.subplots(figsize=(9,5))
for h in colors:
 rows=[json.loads(x) for x in (root/f'runs/{h}/loss.jsonl').read_text().splitlines()]
 ax.plot([r['step'] for r in rows],[r['one_step'] for r in rows],label=labels[h],color=colors[h],alpha=.85)
ax.set(xlabel='Training updates',ylabel='One-step scaled state MSE (sampled)',yscale='log',title='V3 goal-free state prediction (JEPA auxiliary losses logged separately)');ax.legend();fig.tight_layout();fig.savefig(out/'loss.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11,8))
for h in colors:
 rows=[json.loads(x) for x in (root/f'runs/{h}/validation.jsonl').read_text().splitlines()]
 for ax,horizon in zip(axes.flat,[1,10,50,100]):
  ax.plot([r['step'] for r in rows],[r['metrics'][str(horizon)]['all']['object_position_px'] for r in rows],label=labels[h],color=colors[h]);ax.set(title=f'{horizon}-step rollout',xlabel='Training updates',ylabel='Object position error (px)');ax.legend()
fig.tight_layout();fig.savefig(out/'validation_rollout_error.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4))
summary={}
for h in colors:
 report=json.loads((root/f'runs/{h}/test_metrics.json').read_text());summary[h]=report
 for ax,field,title in zip(axes,['object_position_px','object_angle_deg'],['Object position error (px)','Object angle error (degrees)']):
  ax.plot([1,10,50,100],[report['metrics'][str(k)]['all'][field] for k in [1,10,50,100]],'o-',color=colors[h],label=labels[h]);ax.set(xlabel='Prediction horizon (steps)',ylabel=title);ax.legend()
baseline=summary['mlp1']['metrics']
for ax,field in zip(axes,['persistence_object_px','persistence_angle_deg']):
 ax.plot([1,10,50,100],[baseline[str(k)]['all'][field] for k in [1,10,50,100]],'--',color='#999999',label='Persistence');ax.legend()
fig.tight_layout();fig.savefig(out/'test_rollout_error.png',dpi=180);plt.close(fig)
(out/'test_summary.json').write_text(json.dumps(summary,indent=2))
def arena(state,letter):
 img=np.full((480,480,3),(239,244,241),np.uint8)
 cv2.rectangle(img,(8,8),(472,472),(188,198,184),1)
 if np.isfinite(state).all():
  x,y,a=map(float,state[2:5]);c,s=np.cos(a),np.sin(a);rot=np.array([[c,-s],[s,c]])
  if abs(x)<2000 and abs(y)<2000:
   rings=[np.rint((np.array(r)@rot.T+[x,y])*.75).astype(np.int32) for r in glyphs[letter]]
   cv2.fillPoly(img,rings,(67,126,237),cv2.LINE_AA);cv2.polylines(img,rings,True,(39,75,158),1,cv2.LINE_AA)
  if np.max(np.abs(state[:2]))<2000:cv2.circle(img,tuple(np.rint(state[:2]*.75).astype(int)),12,(47,40,26),-1,cv2.LINE_AA)
  if x<0 or x>640 or y<0 or y>640:cv2.putText(img,'Object outside arena',(90,240),cv2.FONT_HERSHEY_SIMPLEX,.6,(50,50,160),2)
 return img
for h in colors:
 run=root/f'runs/{h}';demos=json.loads((run/'demos.json').read_text());video=cv2.VideoWriter(str(out/f'truth_vs_{h}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(960,560))
 assert video.isOpened()
 for demo in demos:
  d=np.load(run/demo['file']);truth=d['truth'];pred=d['pred'];n=len(truth)
  for frame in range(360):
   idx=min(n-1,round(frame/359*(n-1)))
   img=np.full((560,960,3),(31,27,18),np.uint8)
   img[48:528,:480]=arena(truth[idx],demo['letter']);img[48:528,480:]=arena(pred[idx],demo['letter'])
   pe=np.linalg.norm(pred[idx,2:4]-truth[idx,2:4]);ae=abs(np.arctan2(np.sin(pred[idx,4]-truth[idx,4]),np.cos(pred[idx,4]-truth[idx,4])))*180/np.pi
   cv2.putText(img,f'True | {demo["letter"]} | held-out trajectory',(16,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(239,244,241),1,cv2.LINE_AA)
   cv2.putText(img,f'Predicted | {labels[h]}',(496,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(239,244,241),1,cv2.LINE_AA)
   cv2.putText(img,f't={idx*.05:.2f}s | full rollout, time-compressed | position error {pe:.1f}px | angle {ae:.1f}deg',(16,550),cv2.FONT_HERSHEY_SIMPLEX,.5,(239,244,241),1,cv2.LINE_AA)
   video.write(img)
 video.release()
# Browser-ready states and curves for later website rendering.
web={'glyphs':glyphs,'models':labels,'dt':.05,'episodes':[]}
for demo in json.loads((root/'runs/mlp1/demos.json').read_text()):
 item={**demo,'predictions':{}}
 for name in colors:
  with np.load(root/'runs'/name/demo['file']) as d:
   assert np.isfinite(d['pred']).all()
   item['truth']=d['truth'].round(4).tolist();item['predictions'][name]=d['pred'].round(4).tolist()
 web['episodes'].append(item)
(out/'episodes.json').write_text(json.dumps(web))
curves={name:{key:[json.loads(x) for x in (root/'runs'/name/(key+'.jsonl')).read_text().splitlines()] for key in ['loss','validation']} for name in colors}
(out/'curves.json').write_text(json.dumps(curves))
(out/'READY.json').write_text(json.dumps({'state':'complete','videos':[f'truth_vs_{h}.mp4' for h in colors],'test_trajectories_per_model':12480,'video_examples':'6 fixed held-out examples; original actions; no ground-truth state injection after initial context','video_time':'each complete trajectory compressed to 12 seconds'}))
print('REPORT_READY',flush=True)
