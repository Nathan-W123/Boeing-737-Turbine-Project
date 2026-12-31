"""Turn clip.mp4 into the moving picture at the top of the README. Needs ffmpeg and Pillow. Run from the viewer folder."""
import subprocess
from PIL import Image

W, H = 960, 540
raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', 'clip.mp4', '-vf', f'scale={W}:{H}:flags=lanczos',
                      '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
size = W * H * 3
frames = [Image.frombytes('RGB', (W, H), raw[i:i + size]) for i in range(0, len(raw), size)]
# kmax=2 stores a full frame at least every second frame. Without that, fading name tags leave smudges behind.
frames[0].save('../pictures/engine_running.webp', save_all=True, append_images=frames[1:], duration=50, loop=0,
               quality=62, method=4, kmin=1, kmax=2)
