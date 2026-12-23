"""Render a text-free, accelerating camera pullback over 6240 distinct recorded trajectories."""
import os
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import shutil
import time
import cv2
import numpy as np
from push_any_letter.geometry import make_glyph, polygons, default_font

ROWS,COLS=60,104
DURATION=32.
BACKGROUND=(18,27,31)
PAPER=(241,244,239)
ORANGE=(237,126,67)
TEAL=(43,154,143)
G=None
REGIONS=[(51,29,52,30),(48,28,55,32),(42,24,62,36),(26,15,78,45),(0,0,104,60)]
HEIGHTS=[1.08,4.3,12.5,30.8,61.2]
PULLS=[(3.,4.4),(8.,9.5),(13.,14.6),(19.,21.)]


def ease(x):
    x=np.clip(x,0,1)
    return x*x*x*(x*(x*6-15)+10)


def stage(t):
    current=0
    for i,(start,end) in enumerate(PULLS):
        if t>=end:current=i+1
        elif t>=start:return i,i+1,(t-start)/(end-start)
        else:break
    return current,current,0.


def snap(u):
    u=float(np.clip(u,0,1))
    return u**3/(u**3+(1-u)**3)


def camera(t):
    previous,current,u=stage(t);s=snap(u)
    height=math.exp(math.log(HEIGHTS[previous])*(1-s)+math.log(HEIGHTS[current])*s)
    a,b=REGIONS[previous],REGIONS[current]
    cx=((a[0]+a[2])*(1-s)+(b[0]+b[2])*s)/2
    cy=((a[1]+a[3])*(1-s)+(b[1]+b[3])*s)/2
    return height,cx,cy


def initialize(compact,width,height,fps):
    global G
    cv2.setNumThreads(1)
    root=Path(compact)
    manifest=json.loads((root/'manifest.json').read_text())
    episodes=manifest['episodes'];assert len(episodes)==6240
    recorded_font=episodes[0]['metadata']['font_path']
    font=recorded_font if Path(recorded_font).is_file() else default_font()
    digest=hashlib.sha256(Path(font).read_bytes()).hexdigest()
    assert all(e['metadata']['font_sha256']==digest for e in episodes)
    order=np.random.default_rng(20261026).permutation(6240)
    hero=next(i for i,e in enumerate(episodes) if e['letter']=='T' and e['angle']==30 and e['slot']==2)
    cell=29*COLS+51;current=int(np.where(order==hero)[0][0]);order[current],order[cell]=order[cell],order[current]
    episodes=[episodes[i] for i in order]
    shapes={}
    for letter in sorted({e['letter'] for e in episodes}):
        glyph=make_glyph(letter,font)
        shapes[letter]=[np.asarray(ring.coords,dtype=np.float32) for poly in polygons(glyph.geometry)
                        for ring in [poly.exterior,*poly.interiors]]
    offsets=np.array([e['offset'] for e in episodes]);lengths=np.array([e['length'] for e in episodes])
    # Per-cell deterministic rates preserve chronological order, with every
    # rollout traversing its whole recorded duration over the montage.
    obs=np.load(root/'observations.npy',mmap_mode='r')
    yy,xx=np.mgrid[0:height,0:width].astype(np.float32)
    radial=np.clip(((xx-width/2)/(width*.7))**2+((yy-height/2)/(height*.7))**2,0,1)
    G=dict(root=root,episodes=episodes,offsets=offsets,lengths=lengths,obs=obs,shapes=shapes,
           W=width,H=height,fps=fps,radial=radial,hero=cell)


def contours(rings,pose,origin,scale):
    x,y,a=pose;c,s=math.cos(float(a)),math.sin(float(a))
    rotation=np.array([[c,-s],[s,c]],dtype=np.float32)
    return [np.rint((ring@rotation.T+np.array([x,y]))*scale+origin).astype(np.int32) for ring in rings]


def draw_scene(canvas,index,state,x,y,size,opacity,internal_lines):
    w,h=G['W'],G['H']
    gap=0.
    origin=np.array([x+gap/2,y+gap/2]);side=size-gap;scale=side/640
    def color(rgb):
        return tuple(int(round(a*opacity+b*(1-opacity))) for a,b in zip(rgb,BACKGROUND))
    left,top=int(math.floor(origin[0])),int(math.floor(origin[1]))
    right,bottom=int(math.ceil(origin[0]+side)),int(math.ceil(origin[1]+side))
    cv2.rectangle(canvas,(left,top),(right,bottom),color(PAPER),-1)
    if size>140:
        for gx in range(30,630,24):
            px=int(round(origin[0]+gx*scale))
            if px<0 or px>=w:continue
            for gy in range(30,630,24):
                py=int(round(origin[1]+gy*scale))
                if 0<=py<h:cv2.circle(canvas,(px,py),max(1,int(scale)),color((216,224,216)),-1,cv2.LINE_AA)
    if internal_lines>.001:
        a=np.rint(origin+10*scale).astype(int);b=np.rint(origin+630*scale).astype(int)
        line_color=tuple(int(x*internal_lines+y*(1-internal_lines)) for x,y in zip((184,198,188),PAPER))
        cv2.rectangle(canvas,tuple(a),tuple(b),color(line_color),max(1,round(2*scale)),cv2.LINE_AA)
    rings=G['shapes'][G['episodes'][index]['letter']]
    goal=contours(rings,state[5:8],origin,scale)
    cv2.fillPoly(canvas,goal,color((215,232,226)),lineType=cv2.LINE_AA)
    cv2.polylines(canvas,goal,True,color(TEAL),max(1,round(2*scale)),cv2.LINE_AA)
    if size>120:
        shadow=state[2:5].copy();shadow[:2]+=[3,5]
        cv2.fillPoly(canvas,contours(rings,shadow,origin,scale),color((221,226,220)),lineType=cv2.LINE_AA)
    obj=contours(rings,state[2:5],origin,scale)
    cv2.fillPoly(canvas,obj,color(ORANGE),lineType=cv2.LINE_AA)
    if size>90:cv2.polylines(canvas,obj,True,color((158,75,39)),max(1,round(2*scale)),cv2.LINE_AA)
    point=tuple(np.rint(origin+state[:2]*scale).astype(int))
    cv2.circle(canvas,point,max(1,round(16*scale)),color((26,40,47)),-1,cv2.LINE_AA)
    if size>90:
        cv2.circle(canvas,point,max(1,round(12*scale)),color((255,255,255)),max(1,round(2*scale)),cv2.LINE_AA)
        cv2.circle(canvas,point,max(1,round(3*scale)),color((216,227,231)),-1,cv2.LINE_AA)


def render_frame(frame):
    t=frame/G['fps'];W,H=G['W'],G['H']
    height,cx,cy=camera(t);scale=H/height
    view_width=W/scale
    c0=max(0,int(math.floor(cx-view_width/2))-1);c1=min(COLS,int(math.ceil(cx+view_width/2))+1)
    r0=max(0,int(math.floor(cy-height/2))-1);r1=min(ROWS,int(math.ceil(cy+height/2))+1)
    grid=np.arange(ROWS*COLS).reshape(ROWS,COLS)
    indices=grid[r0:r1,c0:c1].ravel()
    progress=np.clip(t/(DURATION-.8),0,1)
    positions=progress*(G['lengths'][indices]-1)
    lo=positions.astype(np.int64);fraction=(positions-lo)[:,None]
    a=G['obs'][G['offsets'][indices]+lo]
    b=G['obs'][G['offsets'][indices]+np.minimum(lo+1,G['lengths'][indices]-1)]
    states=a+(b-a)*fraction
    delta=(b[:,4]-a[:,4]+np.pi)%(2*np.pi)-np.pi
    states[:,4]=a[:,4]+delta*fraction[:,0]
    canvas=np.empty((H,W,3),dtype=np.uint8);canvas[:]=BACKGROUND
    previous,current,u=stage(t)
    old,new=REGIONS[previous],REGIONS[current]
    reveal=float(ease((u-.12)/.70)) if previous!=current else 1.
    merging=1-float(ease((u-.45)/.55)) if previous!=current else 0.
    for index,state in zip(indices,states):
        col,row=int(index%COLS),int(index//COLS)
        in_old=old[0]<=col<old[2] and old[1]<=row<old[3]
        in_new=new[0]<=col<new[2] and new[1]<=row<new[3]
        if not in_new:continue
        opacity=1. if in_old else reveal
        if opacity<.001:continue
        x=(index%COLS-cx)*scale+W/2;y=(index//COLS-cy)*scale+H/2
        lines=(1. if current==0 else merging*.8 if not in_old else 0.)
        draw_scene(canvas,int(index),state,x,y,scale,opacity,lines)
    # Only the enclosing frame survives each merge. The old frame dissolves
    # during the next reveal, avoiding a permanent thicket of nested grid lines.
    def frame_box(region,alpha):
        if alpha<=.001:return
        x0,y0,x1,y1=region
        a=(round((x0-cx)*scale+W/2),round((y0-cy)*scale+H/2))
        b=(round((x1-cx)*scale+W/2)-1,round((y1-cy)*scale+H/2)-1)
        shade=tuple(int(x*alpha+y*(1-alpha)) for x,y in zip((107,128,125),PAPER))
        cv2.rectangle(canvas,a,b,shade,max(1,round(W/960)),cv2.LINE_AA)
    if previous!=current:
        frame_box(old,1-float(ease((u-.18)/.5)))
        frame_box(new,reveal)
    else:frame_box(new,1.)
    # Camera shutter integration: radial streaking is tied to scale velocity,
    # not a constant blur, so settled views (especially the final grid) are crisp.
    before=camera(max(0,t-.5/G['fps']))[0];after=camera(t+.5/G['fps'])[0]
    velocity=abs(math.log(after/before))*G['fps']
    strength=min(1.,velocity/.8)
    if strength>.015:
        total=canvas.astype(np.float32)*.20
        for exposure,weight in [(-1.2,.05),(-.9,.08),(-.6,.12),(-.3,.15),(.3,.15),(.6,.12),(.9,.08),(1.2,.05)]:
            factor=float(np.clip(height/camera(max(0,t+exposure/G['fps']))[0],.88,1.12))
            matrix=cv2.getRotationMatrix2D((W/2,H/2),0,factor)
            shifted=cv2.warpAffine(canvas,matrix,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=BACKGROUND)
            total+=shifted*weight
        canvas=np.clip(total,0,255).astype(np.uint8)
        blur=cv2.GaussianBlur(canvas,(0,0),sigmaX=max(.1,8*strength*W/1920))
        mask=(G['radial']*.9*strength)[...,None]
        canvas=np.clip(canvas*(1-mask)+blur*mask,0,255).astype(np.uint8)
    return canvas


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--compact',required=True);p.add_argument('--output',required=True)
    p.add_argument('--width',type=int,default=3840);p.add_argument('--fps',type=int,default=30)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--stills',action='store_true')
    args=p.parse_args();height=args.width*9//16
    destination=Path(args.output);destination.parent.mkdir(parents=True,exist_ok=True)
    if args.stills:
        initialize(args.compact,args.width,height,args.fps)
        for t in [0,3.7,5,8.75,10.5,13.8,16,20,23,30]:
            frame=render_frame(round(t*args.fps))
            cv2.imwrite(str(destination.parent/f'frame_{t:04.1f}.jpg'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
        return
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    command=[ffmpeg,'-y','-loglevel','warning','-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.width}x{height}',
             '-r',str(args.fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','17','-threads','4',
             '-pix_fmt','yuv420p','-movflags','+faststart','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',str(destination)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE)
    frames=round(DURATION*args.fps);started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),
         initializer=initialize,initargs=(args.compact,args.width,height,args.fps)) as pool:
        pending=deque();submitted=0;written=0
        try:
            while written<frames:
                while submitted<frames and len(pending)<args.workers*2:
                    pending.append(pool.submit(render_frame,submitted));submitted+=1
                frame=pending.popleft().result();proc.stdin.write(frame.tobytes());written+=1
                if written%30==0:
                    status={'frames':written,'total':frames,'seconds':round(time.monotonic()-started,1)}
                    (destination.parent/'render_status.json').write_text(json.dumps(status))
                    print(json.dumps(status),flush=True)
        finally:proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('Video encoding failed')
    (destination.parent/'film_manifest.json').write_text(json.dumps({'episodes':6240,'grid':[104,60],
        'duration':DURATION,'fps':args.fps,'resolution':[args.width,height],
        'source':'Recorded pre-action observations plus final observations, original glyph geometry and goal poses',
        'time_mapping':'Each distinct trajectory is time-normalized, in chronological order, to 31.2 seconds; no duplicated tiles',
        'camera':'Four aggressive cubic-rational pullbacks; 9-tap extended shutter blur; each level fades in from black and merges internal cell walls into one outer frame',
        'visible_counts_at_stops':[1,28,240,1560,6240],
        'text_overlays':False,'hero':'T, goal 30 degrees, trajectory slot 2'},indent=2))
    print(destination,flush=True)


if __name__=='__main__':main()
