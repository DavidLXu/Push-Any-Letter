"""Create the 1.5x, four-act project teaser from the downloaded preview."""
from pathlib import Path
import subprocess
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'zoom6240_pulse/push_6240_pulse_preview_1080p.mp4'
DEST = ROOT / 'teaser_four_acts'
DEST.mkdir(exist_ok=True)
W, H, FPS = 1920, 1080, 30
FONT = '/System/Library/Fonts/HelveticaNeue.ttc'
SCENES = [
    ('yet another pushT env?', .12, 1.95, 54, '#F6F5EF', 936),
    ('But hold on...', 3.10, 5.25, 57, '#F6F5EF', 936),
    ('Even more?', 6.55, 8.55, 60, '#F6F5EF', 936),
    ('Push Any Letter', 9.95, 12.67, 132, '#172B31', 540),
]

def smooth(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)

def make_text(text, size, color):
    font = ImageFont.truetype(FONT, size, index=1 if size>100 else 10)
    probe = ImageDraw.Draw(Image.new('RGBA', (1,1)))
    box = probe.textbbox((0,0), text, font=font)
    width, height = box[2]-box[0]+64, box[3]-box[1]+64
    layer = Image.new('RGBA', (width,height))
    draw = ImageDraw.Draw(layer)
    x,y = 32-box[0],32-box[1]
    if size>100:
        for part,ink in [('Push ',color),('Any','#E7783E'),(' Letter',color)]:
            draw.text((x,y),part,font=font,fill=ink)
            x += draw.textlength(part,font=font)
    else:
        draw.text((x,y),text,font=font,fill=color)
    return layer

layers = [make_text(s[0],s[3],s[4]) for s in SCENES]
yy,xx = np.mgrid[:H,:W]
gradient = np.clip((yy-H*.60)/(H*.28),0,1)
gradient = gradient*gradient*(3-2*gradient)
bottom = np.zeros((H,W,4),dtype=np.uint8)
bottom[:,:,:3] = [15,24,29]
bottom[:,:,3] = np.rint(gradient*155).astype(np.uint8)
bottom = Image.fromarray(bottom)
veil = np.zeros((H,W,4),dtype=np.uint8)
veil[:,:,:3] = [241,244,239]
radial = np.exp(-(((xx-W/2)/(W*.39))**2+((yy-H/2)/(H*.34))**2)*2)
veil[:,:,3] = np.rint((.22+.48*radial)*255).astype(np.uint8)
veil = Image.fromarray(veil)
cap = cv2.VideoCapture(str(SOURCE))
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 960
out = DEST / 'push_any_letter_teaser_four_acts_1080p.mp4'
proc = subprocess.Popen(['/opt/homebrew/bin/ffmpeg','-y','-v','error',
    '-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-',
    '-an','-c:v','libx264','-preset','fast','-crf','18','-threads','6',
    '-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
source_index = -1
for frame in range(380):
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
        enter = smooth((t-start)/(.8 if size>100 else .28))
        leave = 1. if size>100 else smooth((end-t)/.16)
        atmosphere = (veil if size>100 else bottom).copy()
        atmosphere.putalpha(atmosphere.getchannel('A').point(lambda a: round(a*enter*leave)))
        image = Image.alpha_composite(image,atmosphere)
        patch = layer.copy()
        patch.putalpha(patch.getchannel('A').point(lambda a: round(a*enter*leave)))
        y = round(cy-patch.height/2+14*(1-enter))
        image.alpha_composite(patch,((W-patch.width)//2,y))
    if frame in [30,120,225,330,375]:
        image.convert('RGB').save(DEST/f'check_{frame:03d}.jpg',quality=95)
    proc.stdin.write(image.convert('RGB').tobytes())
    if frame%120==0: print(f'{frame}/380',flush=True)
proc.stdin.close()
assert proc.wait()==0
cap.release()
(DEST/'edit_manifest.json').write_text(json.dumps(dict(source=str(SOURCE),
    speed=1.5, duration=380/30, fps=30, frames=380, resolution=[W,H],
    captions=[dict(text=s[0],start=s[1],end=s[2],center_y=s[5]) for s in SCENES],
    audio=False),indent=2))
print(out,flush=True)
