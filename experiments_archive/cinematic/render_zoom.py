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
DURATION=38.
BACKGROUND=(18,27,31)
PAPER=(241,244,239)
ORANGE=(237,126,67)
TEAL=(43,154,143)
G=None


def ease(x):
    x=np.clip(x,0,1)
    return x*x*x*(x*(x*6-15)+10)


def camera(t):
    # Logarithmic scale plus minimum-jerk easing gives each pull an acceleration
    # and a gentle stop; short pauses make the changing scale perceptible.
    levels=[(3.,7.,1.05,3.3),(8.,13.,3.3,9.),(14.,20.,9.,24.),(21.,29.,24.,61.)]
    height=1.05
    for start,end,near,far in levels:
        if t>=end:height=far
        elif t>=start:
            height=math.exp(math.log(near)+(math.log(far)-math.log(near))*float(ease((t-start)/(end-start))))
            break
        else:break
    drift=float(ease((t-3)/26))
    return height,51.5+.5*drift,29.5+.5*drift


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


def draw_scene(canvas,index,state,x,y,size,opacity):
    w,h=G['W'],G['H']
    gap=max(1.,size*.025)
    origin=np.array([x+gap/2,y+gap/2]);side=size-gap;scale=side/640
    def color(rgb):
        return tuple(int(round(a*opacity+b*(1-opacity))) for a,b in zip(rgb,BACKGROUND))
    left,top=int(math.ceil(origin[0])),int(math.ceil(origin[1]))
    right,bottom=int(math.floor(origin[0]+side))-1,int(math.floor(origin[1]+side))-1
    cv2.rectangle(canvas,(left,top),(right,bottom),color(PAPER),-1)
    if size>140:
        for gx in range(30,630,24):
            px=int(round(origin[0]+gx*scale))
            if px<0 or px>=w:continue
            for gy in range(30,630,24):
                py=int(round(origin[1]+gy*scale))
                if 0<=py<h:cv2.circle(canvas,(px,py),max(1,int(scale)),color((216,224,216)),-1,cv2.LINE_AA)
        a=np.rint(origin+10*scale).astype(int);b=np.rint(origin+630*scale).astype(int)
        cv2.rectangle(canvas,tuple(a),tuple(b),color((184,198,188)),max(1,round(2*scale)),cv2.LINE_AA)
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
    reveal=float(ease((t-3)/2))
    for index,state in zip(indices,states):
        opacity=1. if index==G['hero'] else reveal
        if opacity<.001:continue
        x=(index%COLS-cx)*scale+W/2;y=(index//COLS-cy)*scale+H/2
        draw_scene(canvas,int(index),state,x,y,scale,opacity)
    # Camera shutter integration: radial streaking is tied to scale velocity,
    # not a constant blur, so settled views (especially the final grid) are crisp.
    before=camera(max(0,t-.5/G['fps']))[0];after=camera(t+.5/G['fps'])[0]
    velocity=abs(math.log(after/before))*G['fps']
    strength=min(1.,velocity/.7)
    if strength>.015:
        total=canvas.astype(np.float32)*.40
        for exposure,weight in [(-.32,.15),(-.16,.15),(.16,.15),(.32,.15)]:
            factor=height/camera(max(0,t+exposure/G['fps']))[0]
            matrix=cv2.getRotationMatrix2D((W/2,H/2),0,factor)
            shifted=cv2.warpAffine(canvas,matrix,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=BACKGROUND)
            total+=shifted*weight
        canvas=np.clip(total,0,255).astype(np.uint8)
        blur=cv2.GaussianBlur(canvas,(0,0),sigmaX=max(.1,4*strength*W/1920))
        mask=(G['radial']*.75*strength)[...,None]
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
        for t in [0,5,9,16,24,30,36.5]:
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
        'time_mapping':'Each distinct trajectory is time-normalized, in chronological order, to 37.2 seconds; no duplicated tiles',
        'camera':'Four eased logarithmic pullbacks; velocity-dependent radial motion blur and peripheral defocus',
        'text_overlays':False,'hero':'T, goal 30 degrees, trajectory slot 2'},indent=2))
    print(destination,flush=True)


if __name__=='__main__':main()
