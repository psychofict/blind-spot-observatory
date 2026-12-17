"""Render a captioned listening study from one fixed transect of the Berlin map."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion
from matplotlib import font_manager

FPS, RATE = 24, 48000
START, STEP, TAIL = 2, .5, 4
Y, X = 535, range(20, 108, 2)
LABELS = ['Trees', 'Grass', 'Crops', 'Built land', 'Water', 'Allotments']
NOTES = (196., 246.9417, 293.6648, 146.8324, 164.8138, 329.6276)
INK, MOSS, RED, PALE, GOLD = '#142f29', '#12654e', '#b23c24', '#f6f5ee', '#ffed75'


def read_path(m):
    """Sample pixel centres every 20 m, inside the buffered test set."""
    rows = []
    for x in X:
        if m['train_blk'][Y, x]:
            raise ValueError("Expected held-out cells")
        label = int(m['cls'][Y, x]) if m['valid'][Y, x] else -1
        score = float(m['epi'][Y, x]) if label >= 0 else None
        rows.append((x, label, score, bool(m['allot'][Y, x])))
    return rows


def sound(rows):
    # A dry, short upper bell has its own rhythm above a split pitched note.
    size = int(RATE * (START + STEP * len(rows) + TAIL))
    mix = np.zeros((size, 2))
    t = np.arange(round(STEP * RATE)) / RATE
    env = (1 - np.exp(-t * 120)) * np.exp(-3.6*t) * np.minimum(1, (STEP-t)*32)
    for i, (_, label, disagreement, mapped) in enumerate(rows):
        if label < 0:
            continue
        f = NOTES[label]
        spread = 36 * disagreement
        start = round((START + i * STEP) * RATE)
        section = mix[start:start + len(t)]
        for sign in (-1, 1):
            phase = 2 * np.pi * (f + sign * spread / 2) * t
            tone = np.sin(phase) + .25 * np.sin(2*phase) + .09 * np.sin(3*phase)
            section += (tone * env)[:, None] * np.array([.5-sign*.11, .5+sign*.11])
        if mapped:
            bell = np.sin(2*np.pi*1174.66*t) + .33*np.sin(2*np.pi*2010*t)
            section += (.63 * bell * env * np.exp(-5*t))[:, None]
    return np.round(mix * 25500 / max(1., np.abs(mix).max())).astype('<i2')


def picture(rgb, m):
    win = np.s_[480:640, :160]
    raw = rgb[:3, win[0], win[1]][::-1].transpose(1, 2, 0)
    lo, hi = np.percentile(raw, (2, 98))
    base = (np.clip((raw-lo)/(hi-lo), 0, 1)**.85 * 210).astype('uint8')
    garden = m['cls'][win] == 5
    base[garden] = base[garden]*.24 + np.array([244, 72, 40])*.76
    a = m['allot'][win]
    base[a & ~binary_erosion(a)] = (255,237,117)
    return Image.fromarray(base).resize((512, 512), Image.Resampling.NEAREST)


def font(size, bold=False, serif=False):
    name = ('DejaVuSerif' if serif else 'DejaVuSans') + ('-Bold' if bold else '') + '.ttf'
    return ImageFont.truetype(str(Path(font_manager.findfont('DejaVu Sans')).parent/name), size)


def label(draw, xy, text, size, colour=INK, bold=False, serif=False):
    face = font(size,bold,serif)
    box = draw.textbbox(xy,text,font=face)
    if box[2] > 1250:
        raise ValueError(f"Text leaves page: {text}")
    draw.text(xy, text, font=face, fill=colour)


def still(photo, rows):
    page = Image.new('RGB', (1280,720), PALE)
    pen = ImageDraw.Draw(page)
    label(pen,(44,21),'BLIND SPOT OBSERVATORY     /     BERLIN',18,MOSS,True)
    label(pen,(44,48),'Where is the garden?',40,INK,True,True)
    label(pen,(853,58),'Sentinel-2    /    26 June 2026',21)
    page.paste(photo, (44,120))
    pen.line((44,104,1236,104),fill=INK,width=2)
    pen.rectangle((56,580,206,621),fill=INK)
    pen.line((69,594,149,594),fill='white',width=3)
    label(pen,(69,598),'250 m',14,'white',True)
    label(pen,(44,640),'Red fill   /   model predicts allotments',17,RED,True)
    label(pen,(44,664),'Yellow outline   /   OpenStreetMap allotments',17,INK,True)
    label(pen,(602,638),'Modified Copernicus Sentinel data 2026 · ESA WorldCover 2021',15)
    label(pen,(602,662),'© OpenStreetMap contributors · openstreetmap.org/copyright',15)
    pen.line((602,620,1236,620),fill=INK,width=1)
    for i, (_, cls, score, mapped) in enumerate(rows):
        x = 602 + 14*i
        if cls >= 0:
            h = max(2, round(300*score))
            pen.rectangle((x,492-h,x+10,492),fill=RED if cls==5 else MOSS)
        if mapped:
            pen.rectangle((x,503,x+10,515),fill=INK)
    label(pen,(602,528),'Taller bars mean more disagreement between models.',19)
    label(pen,(602,556),'A dark mark and a bell mean a mapped allotment.',19)
    label(pen,(602,584),'Silence marks missing data. All 44 samples have data.',18,MOSS)
    return page


def frame(base, rows, i):
    page = base.copy()
    d = ImageDraw.Draw(page)
    end = i >= len(rows)
    row = rows[min(max(i,0),len(rows)-1)]
    px = 44 + round((row[0] + .5) * 3.2)
    py = 120 + round((Y - 480 + .5) * 3.2)
    start, stop = 44+round((X[0]+.5)*3.2), 44+round((X[-1]+.5)*3.2)
    d.line((start,py,stop,py), fill=INK, width=5)
    d.line((start,py,stop,py), fill='white', width=2)
    if 0 <= i < len(rows):
        d.line((start,py,px,py),fill=GOLD,width=3)
        for r,c,w in ((14,INK,6),(14,'white',3)):
            d.ellipse((px-r,py-r,px+r,py+r),outline=c,width=w)
        bx=607+14*i
        d.polygon([(bx-7,389),(bx+7,389),(bx,399)],fill=INK)
        d.rectangle((bx-7,401,bx+7,519),outline=INK,width=2)
    if i < 0:
        title, sub = 'Listen to the line', '44 SAMPLES     /     WEST TO EAST'
        txt=['Each place gets one note.','As models disagree, the note splits.','Listen for a higher bell.']
    elif end:
        title, sub = 'Who could check?', 'A QUESTION FOR A LOCAL GARDENER'
        txt=['The model predicts allotments.','What grows beyond the outlines?','Both sources could miss something.']
    else:
        _, cls, score, mapped = row
        title = LABELS[cls] if cls >= 0 else 'No observation'
        sub = f'MODEL PREDICTION     /     SAMPLE {i+1:02d} OF {len(rows)}'
        txt = [f'Disagreement     {score:.2f}' if cls >= 0 else 'No prediction · silence',
               'Bell   /   inside an allotment outline' if mapped and cls>=0 else
               ('Outside the outlines' if not mapped else 'Inside an allotment outline'),
               'As models disagree, the note splits.']
    label(d,(602,127),sub,17,MOSS,True)
    label(d,(598,158),title,46,RED if 0<=i<len(rows) and row[1]==5 else INK,True,True)
    for j,line in enumerate(txt):
        label(d,(602,241+44*j),line,26,INK if j!=1 else MOSS,j==1)
    return page


def render(data, out, dest):
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(out/'maps.npz') as m:
        layers = {k:m[k] for k in ('cls','valid','train_blk','epi','allot')}
    rows = read_path(layers)
    page = still(picture(np.load(data/'s2.npy',mmap_mode='r'),layers), rows)
    samples = sound(rows)
    with tempfile.TemporaryDirectory(dir=dest) as work:
        work=Path(work)
        with wave.open(str(work/'study.wav'),'wb') as wav:
            wav.setparams((2,2,RATE,0,'NONE',''))
            wav.writeframes(samples.tobytes())
        with (work/'berlin.csv').open('w',newline='') as track:
            w=csv.writer(track,lineterminator='\n')
            w.writerow(['time_s','row','column','prediction','disagreement','inside_osm_allotment'])
            for i,(x,c,s,a) in enumerate(rows):
                w.writerow([START+i*STEP,Y,x,LABELS[c] if c>=0 else 'missing',s,int(a)])
        cmd=['ffmpeg','-v','error','-f','rawvideo','-s','1280x720','-pix_fmt','rgb24',
             '-framerate',str(FPS),'-i','-','-i',str(work/'study.wav'),'-c:v','libx264',
             '-threads','2','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-c:a','aac',
             '-b:a','192k','-movflags','+faststart',str(work/'berlin.mp4')]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
            for i in range(-1,len(rows)+1):
                duration = START if i<0 else TAIL if i==len(rows) else STEP
                buf = frame(page,rows,i).tobytes()
                for _ in range(round(duration*FPS)):
                    p.stdin.write(buf)
            p.stdin.close()
            if p.wait():
                raise RuntimeError('Video encoding failed')
        for name in ('berlin.csv','berlin.mp4'):
            os.replace(work/name,dest/name)


if __name__=='__main__':
    render(*map(Path,sys.argv[1:]))
