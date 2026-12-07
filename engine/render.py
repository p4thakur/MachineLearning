"""ML reel renderer (720x1280, H.264 + AAC).

  python3 render.py spec.json out.mp4 [audio.mp3|-] [frame_from frame_to]   render (optionally a frame range)
  python3 render.py spec.json --preview 1.5,10,22 sheet.png                 contact sheet of stills (240x427 each)
  python3 render.py spec.json --frames 43.5,97.3 big.jpg                    full-size stills side by side (detail check)

Run from the folder that holds style3.html, fonts/ and stages/ (the setup step copies them next to this script).
The stage drawing code is loaded from stages/<spec.kind>.js (default "array") plus any files in spec["stages"].
"""
import json, sys, subprocess, base64, pathlib, io
from playwright.sync_api import sync_playwright

here = pathlib.Path(__file__).parent.resolve()
spec = json.load(open(sys.argv[1]))

FONTS = ['100px A', '500 20px M', 'italic 500 20px M', '700 20px M', '500 20px IN', '700 40px IN', '600 20px O']

def open_page(p):
    b = p.chromium.launch(args=['--allow-file-access-from-files'])
    pg = b.new_page(viewport={'width': 720, 'height': 1280})
    pg.goto(f"file://{here}/{spec.get('engine', 'mlreel.html')}")
    stages = [spec.get('kind', 'array')] + [s for s in spec.get('stages', []) if s != spec.get('kind', 'array')]
    for s in stages:
        f = here / 'stages' / (s if s.endswith('.js') else s + '.js')
        if not f.exists():
            sys.exit(f'missing stage file: {f}')
        pg.add_script_tag(path=str(f))
    pg.evaluate('fs=>Promise.all(fs.map(f=>document.fonts.load(f)))', FONTS)
    pg.wait_for_timeout(400)
    pg.evaluate('s=>{window.SPEC=s}', spec)
    return b, pg

def grab(pg, t, fmt='image/jpeg'):
    pg.evaluate(f'renderFrame({t})')
    d = pg.evaluate(f'document.getElementById("c").toDataURL("{fmt}",0.95)')
    return base64.b64decode(d.split(',', 1)[1])

if sys.argv[2] in ('--preview', '--frames'):
    from PIL import Image
    times = [float(x) for x in sys.argv[3].split(',')]
    outp = sys.argv[4]
    with sync_playwright() as p:
        b, pg = open_page(p)
        ims = [Image.open(io.BytesIO(grab(pg, t))) for t in times]
        b.close()
    if sys.argv[2] == '--preview':
        ims = [im.resize((240, 427)) for im in ims]
        cols = min(6, len(ims))
    else:
        cols = len(ims)
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * w, rows * h), 'black')
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    if sys.argv[2] == '--frames' and sheet.width > 1800:
        sheet = sheet.resize((1800, int(sheet.height * 1800 / sheet.width)))
    sheet.save(outp, quality=88)
    print('saved', outp)
    sys.exit()

out = sys.argv[2]
audio = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != '-' else None
fps = spec['fps']; n = int(round(spec['duration'] * fps))
f0, f1 = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, n)
cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'image2pipe', '-framerate', str(fps), '-i', '-']
if audio:
    cmd += ['-i', audio, '-c:a', 'aac', '-b:a', '192k', '-shortest']
cmd += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'medium', '-movflags', '+faststart', out]
ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
with sync_playwright() as p:
    b, pg = open_page(p)
    for i in range(f0, min(f1, n)):
        ff.stdin.write(grab(pg, i / fps))
        if i % 300 == 0:
            print(i, '/', n, flush=True)
    b.close()
ff.stdin.close(); ff.wait(); print('done', out, f'frames {f0}-{min(f1, n)} of {n}')
