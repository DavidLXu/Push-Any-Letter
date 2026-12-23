"""Create the 1.5x, four-act project teaser from the downloaded preview."""
from pathlib import Path
import subprocess
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'zoom6240_pulse/push_6240_pulse_preview_1080p.mp4'
DEST = ROOT / 'teaser'
DEST.mkdir(exist_ok=True)
W, H, FPS = 1920, 1080, 30
FONT = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
SCENES = [
    ('yet another pushT env?', .12, 1.95, 72, '#F5FF43', 940),
    ('But hold on...', 3.10, 5.25, 76, '#F5FF43', 940),
    ('Even more?', 6.55, 12.30, 80, '#F5FF43', 940),
    ('Push Any Letter', 14.15, 21.34, 164, '#F5FF43', 540),
]

def smooth(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)

def make_text(text, size, color):
    font = ImageFont.truetype(FONT, size)
    probe = ImageDraw.Draw(Image.new('RGBA', (1,1)))
    box = probe.textbbox((0,0), text, font=font, stroke_width=5)
    width, height = box[2]-box[0]+64, box[3]-box[1]+64
    shadow = Image.new('RGBA', (width,height))
    ImageDraw.Draw(shadow).text((32-box[0]+3,32-box[1]+7), text,
        font=font, fill=(0,0,0,220), stroke_width=9, stroke_fill=(0,0,0,220))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    ImageDraw.Draw(shadow).text((32-box[0],32-box[1]), text,
        font=font, fill=color, stroke_width=5, stroke_fill=(15,24,29,255))
    return shadow

layers = [make_text(s[0],s[3],s[4]) for s in SCENES]
cap = cv2.VideoCapture(str(SOURCE))
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 960
out = DEST / 'push_any_letter_teaser_1080p.mp4'
proc = subprocess.Popen(['/opt/homebrew/bin/ffmpeg','-y','-v','error',
    '-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-',
    '-an','-c:v','libx264','-preset','fast','-crf','18','-threads','6',
    '-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
source_index = -1
for frame in range(640):
    target = int(frame*1.5)
    while source_index < target:
        ok, bgr = cap.read()
        assert ok
        source_index += 1
    t = frame/FPS
    image = Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).convert('RGBA')
    for scene, layer in zip(SCENES,layers):
        text,start,end,size,color,cy = scene
        if not start <= t < end:
            continue
        enter = smooth((t-start)/(.65 if size>100 else .22))
        leave = 1. if size>100 else smooth((end-t)/.16)
        patch = layer.copy()
        patch.putalpha(patch.getchannel('A').point(lambda a: round(a*enter*leave)))
        y = round(cy-patch.height/2+28*(1-enter))
        image.alpha_composite(patch,((W-patch.width)//2,y))
    if frame in [30,120,225,480,615]:
        image.convert('RGB').save(DEST/f'check_{frame:03d}.jpg',quality=95)
    proc.stdin.write(image.convert('RGB').tobytes())
    if frame%120==0: print(f'{frame}/640',flush=True)
proc.stdin.close()
assert proc.wait()==0
cap.release()
(DEST/'edit_manifest.json').write_text(json.dumps(dict(source=str(SOURCE),
    speed=1.5, duration=640/30, fps=30, frames=640, resolution=[W,H],
    captions=[dict(text=s[0],start=s[1],end=s[2],center_y=s[5]) for s in SCENES],
    audio=False),indent=2))
print(out,flush=True)
