"""Encode a review copy and verify both complete video streams on the renderer."""
from pathlib import Path
import hashlib
import json
import subprocess
import cv2
import imageio_ffmpeg

root = Path('cinematic/zoom6240_pulse')
master = root / 'push_6240_pulse_4k.mp4'
preview = root / 'push_6240_pulse_preview_1080p.mp4'
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ffmpeg, '-y', '-v', 'error', '-i', str(master), '-vf',
                'scale=1920:1080:flags=lanczos', '-an', '-c:v', 'libx264',
                '-preset', 'fast', '-crf', '23', '-threads', '6',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(preview)], check=True)
checks = {}
for path, size in [(master, [3840, 2160]), (preview, [1920, 1080])]:
    subprocess.run([ffmpeg, '-v', 'error', '-xerror', '-i', str(path),
                    '-f', 'null', '-'], check=True)
    cap = cv2.VideoCapture(str(path))
    actual = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    assert actual == size and frames == 960 and fps == 30, (actual, frames, fps)
    cap.release()
    checks[path.name] = dict(resolution=actual, frames=frames, fps=fps,
                            seconds=frames/fps, bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            full_decode='passed')
(root / 'video_checks.json').write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2), flush=True)
