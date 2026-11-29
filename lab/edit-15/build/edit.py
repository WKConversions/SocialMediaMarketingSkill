"""edit-15: the 1851 Crystal Palace story reel, in the client's Prime story style, rendered in one pass.

    venv-qc/bin/python -I build/edit.py   ->  out/crystal_palace_FINAL.mp4

Picture: the speaker as filmed (no grade), pauses cut to ~0.18 s, Prime captions (the pipeline's own typesetter,
Difference blend, emphasis words with punch-in), period images of the Great Exhibition (1851-54 prints), one short
motion-design moment, negative flash frames on the cuts. Hooks: the black frame opens from the centre (ease-out,
0.9 s), and a 0.5 s Crystal Palace insert on "Crystal Palace". The end closes the frame again, so the reel loops.
Sound: voice -15 LUFS; the caption shutter on every caption and a hit on emphasis words (pipeline sfx.build); whoosh
into/out of images and the canvas, clicks on canvas elements; the client's track placed so its four taps fall at the
end of fragment 1 and the music proper starts on fragment 2's first frame; music automated (up in pauses and on the
visuals, ~7 dB under the voice), fade over the last 1.2 s; master -14 LUFS through a latency-compensated limiter.
"""
import json, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

E = "/home/user/SocialMediaMarketingSkill/lab/edit-15"
SK = "/home/user/SocialMediaMarketingSkill/social-video-editor"
LAB = "/home/user/SocialMediaMarketingSkill/lab"
sys.path.insert(0, f"{SK}/scripts")
import plan as planmod, render_captions as rc, sfx as sfxmod          # noqa: E402
from common import load_style                                          # noqa: E402

FPS, W, H, SR = 30, 1080, 1920, 48000
# (clip, file, first source frame, end source frame (excl.), view crop): speech + ~0.09 s, the long pause in 7511 cut
SEGS = [("7510", f"{E}/src/IMG_7510.mov", 7, 194, 1.0),
        ("7511", f"{E}/src/IMG_7511.mov", 8, 74, 1.08),
        ("7511", f"{E}/src/IMG_7511.mov", 84, 111, 1.08),
        ("7512", f"{E}/src/IMG_7512.mov", 11, 173, 1.0),
        ("7513", f"{E}/src/zip/IMG_7513.mov", 18, 126, 1.0),
        ("7514", f"{E}/src/zip/IMG_7514.mov", 3, 123, 1.08)]
TL0 = np.cumsum([0] + [s[3] - s[2] for s in SEGS]).tolist()            # timeline start frame of each segment
END_SPEECH = TL0[-1]                                                    # 670: the last frame of footage + 1
N = END_SPEECH + 15                                                     # 0.5 s of black after the frame closes
T2 = TL0[1] / FPS                                                       # fragment 2's first frame (s)
SONG0 = T2 - 0.625                                                      # song t=0: taps at 0.055-0.485, music at 0.625
os.makedirs(f"{E}/build/tmp", exist_ok=True); os.makedirs(f"{E}/out", exist_ok=True)
log = lambda *a: print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ helpers
def eo_quint(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 5
def eo_cubic(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ei_cubic(x): x = min(max(x, 0.0), 1.0); return x ** 3
def eio_cubic(x): x = min(max(x, 0.0), 1.0); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def eo_expo(x): x = min(max(x, 0.0), 1.0); return (1 - 2 ** (-10 * x)) / (1 - 2 ** -10)


def decode(path, ch=2, extra=()):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, *extra, "-vn", "-ac", str(ch), "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).copy()
    return x.reshape(-1, ch) if ch > 1 else x


def lufs(x):
    ch = 1 if x.ndim == 1 else x.shape[1]
    p = subprocess.run(["ffmpeg", "-v", "info", "-nostdin", "-f", "f32le", "-ar", str(SR), "-ac", str(ch), "-i", "-", "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                       input=np.ascontiguousarray(x, np.float32).tobytes(), capture_output=True)
    t = p.stderr.decode(errors="replace"); i = t.rfind(" I:")
    return float(t[i + 3:].split("LUFS")[0])


def speech_segments(x):
    hop = SR // 100; n = len(x) // hop
    db = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    act = db > np.percentile(db, 8) + 12
    segs, i = [], 0
    while i < n:
        if act[i]:
            j = i
            while j < n and act[j]: j += 1
            segs.append([i / 100, j / 100]); i = j
        else: i += 1
    out = []
    for s in segs:
        if out and s[0] - out[-1][1] < 0.12: out[-1][1] = s[1]
        else: out.append(s)
    return [s for s in out if s[1] - s[0] > 0.05]


# ------------------------------------------------------------------------------------------------ 1. voice
log("voice ...")
voice = np.zeros(int(round(N / FPS * SR)), np.float32)
for (c, f, f0, f1, _), t0 in zip(SEGS, TL0):
    d = (f1 - f0) / FPS
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{f0 / FPS:.6f}", "-t", f"{d + 0.05:.6f}", "-i", f, "-vn", "-ac", "1", "-ar", str(SR),
                          "-af", "asetpts=PTS-STARTPTS,highpass=f=80", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).copy(); n = int(round(d * SR))
    x = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
    fi, fo = int(0.005 * SR), int(0.03 * SR)
    x[:fi] *= np.linspace(0, 1, fi) ** 2; x[-fo:] *= np.linspace(1, 0, fo) ** 2
    i0 = int(round(t0 / FPS * SR)); voice[i0:i0 + n] = x
g_voice = -15.0 - lufs(np.stack([voice, voice], 1))
voice *= 10 ** (g_voice / 20)
log(f"  voice gain {g_voice:+.1f} dB")

# ------------------------------------------------------------------------------------------------ 2. words -> plan
WJ = json.load(open(f"{E}/src/words.json"))
words = []
for clip in ["7510", "7511", "7512", "7513", "7514"]:
    segs = speech_segments(decode(f"{E}/build/aud/{clip}.wav", 1))
    ws = [[s, e, w] for s, e, w in WJ[clip]]
    for k, (s, e, w) in enumerate(ws):           # Whisper starts phrases early: the first word of each speech run
        first = next((sg for sg in segs if sg[0] < e - 0.05 and sg[1] > s and (k == 0 or ws[k - 1][1] <= sg[0] + 0.06)), None)
        ws[k][0] = first[0] if first else min(s + 0.03, e - 0.06)        # starts where the voice does
    for (c, f, f0, f1, _), t0 in zip(SEGS, TL0):
        if c != clip: continue
        for s, e, w in ws:
            if f0 / FPS <= s < f1 / FPS:
                words.append(dict(word=w, start=round(t0 / FPS + s - f0 / FPS, 3), end=round(min(t0 / FPS + e - f0 / FPS, (t0 + f1 - f0) / FPS), 3), score=1.0))
style = load_style("prime")


class _Clip:
    fps, n_frames = FPS, N
    def to_dict(self): return dict(fps=FPS, frames=N, width=W, height=H, source="edit-15 timeline")


transcript = " ".join(w["word"] for w in words)
emph = ["manufacturers", "crystal", "explaining", "showcased", "selling", "visible", "understand", "sell"]   # punch-ins stay inside their shot
plan = planmod.build(words, "en", transcript, style, "prime", _Clip(), emphasis=emph)
for c in plan["captions"]:                     # the first "value" (fragment 3) is an emphasis word too
    if c["text"].lower() == "value": c["class"] = "script"; break
cuts = [t / FPS for t in TL0[1:-1] if t != TL0[2]]            # clip boundaries: a caption never spans two sentences/clips
caps = plan["captions"]; i = 0
while i < len(caps):
    ws = caps[i]["words"]; j = next((m for m in range(1, len(ws)) if any(ws[m - 1]["start"] < b <= ws[m]["start"] for b in cuts)), None)
    if j:
        caps.insert(i + 1, {"text": " ".join(w["word"].strip(".,?!") for w in ws[j:]).lower(), "class": "sans", "words": ws[j:],
                            "start": planmod.caption_start(ws[j]["start"], 1, FPS)})
        caps[i]["words"] = ws[:j]; caps[i]["text"] = " ".join(w["word"].strip(".,?!") for w in ws[:j]).lower()
    i += 1
planmod.normalise(plan, style)
json.dump(plan, open(f"{E}/build/plan.json", "w"), indent=1)
for c in plan["captions"]:
    log(f"  {c['start']:6.2f}  f{int(np.ceil(c['start'] * FPS - 1e-9)):3d}  {c['class']:6s} {c['text']}")
if plan.get("problems"): log("  PLAN PROBLEMS:", plan["problems"])
def wt(word, after=0.0): return next(w["start"] for w in words if w["word"].strip(".,?!").lower() == word and w["start"] >= after)


# ------------------------------------------------------------------------------------------------ 3. events
F_TRANSEPT = (int(np.ceil((wt("manufacturers") - 1 / FPS) * FPS - 1e-9)), None)
F_TRANSEPT = (F_TRANSEPT[0], int(np.ceil((wt("in", 3.0) - 1 / FPS) * FPS - 1e-9)))
F_PALACE = (int(np.ceil((wt("crystal") - 1 / FPS) * FPS - 1e-9)),); F_PALACE = (F_PALACE[0], F_PALACE[0] + 15)
F_MACH = (TL0[2], TL0[3])                                       # from the pause cut to the end of fragment 2
t_motion, t_design = wt("motion"), wt("design")
t_value, t_visible = wt("value", 14.0), wt("visible")
MD_IN, MD_OUT = t_motion - 0.05, t_visible + 0.35
T_CLOSE = END_SPEECH / FPS - 0.34                              # after "sell." the frame closes over 0.33 s, with the footage
NEG = {TL0[1], TL0[1] + 1, TL0[4], TL0[5], F_TRANSEPT[0], F_PALACE[0], F_PALACE[0] + 1, F_MACH[0]}
log(f"  transept {F_TRANSEPT} palace {F_PALACE} machinery {F_MACH}  md {MD_IN:.2f}-{MD_OUT:.2f}  close {T_CLOSE:.2f}  song0 {SONG0:.3f}")
KF_T = [t_design + 0.25, t_value, t_visible + 0.30]             # keyframes on the canvas timeline
KF_POP = [t_design + 0.12, t_design + 0.30, t_design + 0.48]
PH0, PH1 = t_design, t_visible + 0.30


# ------------------------------------------------------------------------------------------------ 4. sound
log("sound ...")
sfx_path = f"{E}/build/tmp/sfx_captions.wav"
placed = sfxmod.build(plan, style, sfx_path)
fx = decode(sfx_path, 2)
n_s = len(voice); fx = fx[:n_s] if len(fx) >= n_s else np.pad(fx, ((0, n_s - len(fx)), (0, 0)))


def add_fx(path, t_peak, gain_db, peak="env"):
    s = decode(path, 2); s = s / (np.abs(s).max() + 1e-9)
    env = np.convolve(np.abs(s).mean(1), np.ones(480) / 480, "same")
    p = int(np.argmax(env)) if peak == "env" else int(np.argmax(np.abs(s).mean(1) > 0.1 * np.abs(s).max()))
    i0 = int(round(t_peak * SR)) - p
    a, b = max(0, i0), min(n_s, i0 + len(s))
    if b > a: fx[a:b] += s[a - i0:b - i0] * 10 ** (gain_db / 20)


M3, M2, M4 = f"{LAB}/marsops-03/sfx", f"{LAB}/marsops-02/sfx", f"{LAB}/marsops-03/sfx"
WH_FAST = f"{M3}/mixkit-2607-fast-air-woosh/mixkit-2607-fast-air-woosh.wav"
WH_AIR = f"{M3}/mixkit-1489-air-woosh/mixkit-1489-air-woosh.wav"
WH_SWEEP = f"{M3}/mixkit-168-fast-air-sweep-transition/mixkit-168-fast-air-sweep-transition.wav"
WH_3 = f"{M3}/bsb-whoosh-3-s1795/whoosh-3-s1795.wav"
WH_6 = f"{M3}/bsb-whoosh-6-s1799/whoosh-6-s1799.wav"
CLICK = f"{M3}/mixkit-2577-interface-device-click/mixkit-2577-interface-device-click.wav"
add_fx(WH_FAST, 0.14, -17)                                      # the frame opens
add_fx(WH_3, F_TRANSEPT[0] / FPS, -19)                          # into the images (scene to scene: peak on the cut)
add_fx(WH_AIR, F_PALACE[0] / FPS, -15)
add_fx(WH_6, F_MACH[0] / FPS, -19)
add_fx(WH_SWEEP, MD_IN + 0.16, -15)                             # into the canvas
for t in KF_POP: add_fx(CLICK, t, -15, peak="onset")            # keyframes pop up: click
add_fx(WH_FAST, MD_OUT - 0.12, -16)                             # out of the canvas
add_fx(WH_AIR, T_CLOSE + 0.30, -20)                             # the frame closes

song = decode(f"{E}/music/color_violet.mp3", 2)
i_song = int(round(SONG0 * SR))
mus = np.zeros((n_s, 2), np.float32); seg = song[:n_s - i_song]; mus[i_song:i_song + len(seg)] = seg
mus[i_song:i_song + 480] *= np.linspace(0, 1, 480)[:, None]
g_mus = (-15.0 - 7.0) - lufs(song[int(0.625 * SR): int(0.625 * SR) + (n_s - int(round(T2 * SR)))])
# automation (dB) on a 10 ms grid: up in the pauses (gentle duck under the voice), up on the visuals, up at the end
hop = SR // 100; n10 = n_s // hop + 1; tt = np.arange(n10) / 100
vr = np.pad(voice, (0, n10 * hop - n_s))[:n10 * hop].reshape(n10, hop)
vdb = 20 * np.log10(np.sqrt((vr ** 2).mean(1)) + 1e-9); act = (vdb > vdb.max() - 32).astype(float)
sm = np.zeros(n10); a_att, a_rel = 1 - np.exp(-1 / 3), 1 - np.exp(-1 / 30)
for i in range(1, n10): sm[i] = sm[i - 1] + (act[i] - sm[i - 1]) * (a_att if act[i] > sm[i - 1] else a_rel)
auto = 2.5 * (1 - sm)


def bump(t0, t1, db, r=0.3):
    up = np.clip((tt - (t0 - r)) / r, 0, 1); dn = np.clip(((t1 + r) - tt) / r, 0, 1)
    return db * (0.5 - 0.5 * np.cos(np.pi * np.minimum(up, dn)))


auto += bump(F_MACH[0] / FPS, F_MACH[1] / FPS, 2.5) + bump(MD_IN, MD_OUT, 2.0) + bump(wt("sell", 20.0) + 0.25, N / FPS + 1, 3.0)
gain = 10 ** ((g_mus + np.interp(np.arange(n_s) / SR, tt, auto)) / 20)
tf = np.arange(n_s) / SR; fade0 = N / FPS - 1.2
gain *= np.where(tf < fade0, 1.0, 0.5 + 0.5 * np.cos(np.pi * np.clip((tf - fade0) / 1.2, 0, 1)))
mus *= gain[:, None].astype(np.float32)
log(f"  music base gain {g_mus:+.1f} dB")
mix = np.stack([voice, voice], 1) + fx + mus
g_mix = -14.0 - lufs(mix)


def master(g):
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-af", f"volume={g:.2f}dB,alimiter=limit=0.79:level=false:latency=1", "-f", "f32le", "-"],
                       input=np.ascontiguousarray(mix, np.float32).tobytes(), capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.float32).reshape(-1, 2)


fin = master(g_mix); L = lufs(fin)
if abs(L + 14.0) > 0.3: fin = master(g_mix + (-14.0 - L)); L = lufs(fin)
fin = np.pad(fin, ((0, max(0, n_s - len(fin))), (0, 0)))[:n_s]
subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_s16le", f"{E}/build/tmp/final.wav"],
               input=np.ascontiguousarray(fin, np.float32).tobytes(), check=True)
log(f"  master {L:.1f} LUFS; stems: voice {lufs(np.stack([voice, voice], 1)):.1f}, music {lufs(mus[int(T2 * SR):]):.1f} LUFS")

# ------------------------------------------------------------------------------------------------ 5. picture
log("picture ...")


def reader(src, f0, f1, s):
    crop = f"crop=trunc(iw/{s}/2)*2:trunc(ih/{s}/2)*2," if s != 1.0 else ""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{(f0 - 0.5) / FPS:.6f}", "-i", src, "-frames:v", str(f1 - f0), "-fps_mode", "passthrough",
                          "-vf", f"{crop}scale={W}:{H}:flags=lanczos:in_color_matrix=bt709:in_range=tv,format=rgb24", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    last = None
    for _ in range(f1 - f0):
        b = p.stdout.read(W * H * 3)
        if len(b) == W * H * 3: last = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        yield last
    p.stdout.close(); p.wait()


def rgb(path): return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
def first_jpg(d): return next(os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".jpg"))
def sharpen(img, a=0.45, s=1.1): return cv2.addWeighted(img, 1 + a, cv2.GaussianBlur(img, (0, 0), s), -a, 0)


def window(img, cx, cy, hw):
    k = hw / H
    M = np.float32([[k, 0, cx - k * W / 2], [0, k, cy - k * H / 2]])
    return sharpen(cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT))


IMG_T = rgb(first_jpg(f"{E}/broll/transept")); IMG_M = rgb(first_jpg(f"{E}/broll/machinery")); IMG_P = rgb(first_jpg(f"{E}/broll/palace"))
ph, pw = IMG_P.shape[:2]
_bg = cv2.resize(IMG_P, (int(480 * pw / ph), 480), interpolation=cv2.INTER_AREA)
_bg = _bg[:, (_bg.shape[1] - 270) // 2:(_bg.shape[1] - 270) // 2 + 270]
PAL_BG = (cv2.resize(cv2.GaussianBlur(_bg, (0, 0), 9), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) * 0.38)
YY = (np.arange(H, dtype=np.float32) + 0.5)[:, None]; XX = (np.arange(W, dtype=np.float32) + 0.5)[None, :]


def palace(u):
    z = 1.42 + (1.26 - 1.42) * eo_expo(u)                     # the print settles into place (zoom-out reveal)
    k = pw / (W * z); cx, cy = 0.55 * pw, 0.54 * ph
    M = np.float32([[k, 0, cx - k * W / 2], [0, k, cy - k * H / 2]])
    fg = sharpen(cv2.warpAffine(IMG_P, M, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)).astype(np.float32)
    top, bot = H / 2 - cy / k, H / 2 + (ph - cy) / k
    a = np.clip((YY - top) / 16, 0, 1) * np.clip((bot - YY) / 16, 0, 1)
    return (fg * a[..., None] + PAL_BG * (1 - a[..., None])).astype(np.uint8)


# canvas (motion design): dark board with a dot grid, the speaker as a selected layer, a keyframe timeline
MD_BG = np.full((H, W, 3), (17, 17, 20), np.uint8)
for y in range(30, H, 48):
    for x in range(18, W, 48): cv2.circle(MD_BG, (x, y), 2, (50, 50, 57), -1, cv2.LINE_AA)
PINK = (226, 139, 139)
FONT = f"{SK}/assets/fonts/inter/Inter-Variable.ttf"
SW, SH = 940, 150


def strip_image():
    ss = 2; im = Image.new("RGBA", (SW * ss, SH * ss), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, SW * ss - 1, SH * ss - 1), radius=24 * ss, fill=(29, 29, 34, 238))
    for i, x in enumerate(range(210, 912, 35)):
        d.line((x * ss, 14 * ss, x * ss, (14 + (12 if i % 4 == 0 else 6)) * ss), fill=(78, 78, 88, 255), width=2 * ss)
    f = ImageFont.truetype(FONT, 25 * ss, layout_engine=ImageFont.Layout.RAQM)
    try: f.set_variation_by_axes([32, 560])
    except Exception: pass
    for label, y in (("Position", 72), ("Scale", 118)):
        d.text((30 * ss, y * ss), label, font=f, fill=(176, 176, 186, 255), anchor="lm")
        d.line((210 * ss, y * ss, 910 * ss, y * ss), fill=(60, 60, 70, 255), width=2 * ss)
    im = im.resize((SW, SH), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255
    return a[..., :3] * 255, a[..., 3:]


STRIP_RGB, STRIP_A = strip_image()
ROWS = [72, 118, 118]                                           # keyframe rows: position, scale, scale


def ph_x(t): return 210 + 700 * min(max((t - PH0) / (PH1 - PH0), 0), 1)


def panel_scale(t):
    if t < MD_IN or t > MD_OUT: return 1.0
    s = 1 - 0.26 * eo_cubic((t - MD_IN) / 0.33)
    s += 0.06 * eio_cubic((t - t_value) / 0.30)
    s += 0.20 * eio_cubic((t - t_visible) / 0.35)
    return min(s, 1.0)


def canvas(frame, t):
    s = panel_scale(t)
    if s >= 0.9999: return frame
    cy = 960 - (1 - s) / 0.26 * 100 if s <= 0.74 + 1e-6 else 960 - min((1 - s) / 0.26, 1) * 100
    r = 30 * min((1 - s) / 0.26, 1)
    M = np.float32([[s, 0, 540 - s * 540], [0, s, cy - s * 960]])
    lay = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
    hx, hy = s * 540, s * 960
    qx = np.abs(XX - 540) - (hx - r); qy = np.abs(YY - cy) - (hy - r)
    d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
    a = np.clip(0.5 - d, 0, 1)[..., None]
    sh = np.clip(0.5 - (d - 0), 0, 1)                           # soft shadow of the layer on the board
    sh = cv2.GaussianBlur(np.roll(sh, 14, axis=0), (0, 0), 18)[..., None]
    out = MD_BG.astype(np.float32) * (1 - 0.55 * sh)
    out = out * (1 - a) + lay * a
    ui = min(eo_cubic((t - (t_motion + 0.10)) / 0.15), 1 - eo_cubic((t - (t_visible + 0.12)) / 0.2))
    if ui > 0.002:                                              # selection box with handles (the layer is selected)
        ov = out.copy(); g = 12 + 18 * (1 - eo_cubic((t - (t_motion + 0.10)) / 0.15))
        x0, y0, x1, y1 = 540 - hx - g, cy - hy - g, 540 + hx + g, cy + hy + g
        P = lambda x, y: (int(round(x * 16)), int(round(y * 16)))
        cv2.rectangle(ov, P(x0, y0), P(x1, y1), PINK, 2, cv2.LINE_AA, 4)
        for hxp in (x0, 540, x1):
            for hyp in (y0, cy, y1):
                if hxp == 540 and hyp == cy: continue
                cv2.rectangle(ov, P(hxp - 9, hyp - 9), P(hxp + 9, hyp + 9), (250, 250, 250), -1, cv2.LINE_AA, 4)
                cv2.rectangle(ov, P(hxp - 9, hyp - 9), P(hxp + 9, hyp + 9), PINK, 2, cv2.LINE_AA, 4)
        out = out * (1 - ui) + ov * ui
    st = min(eo_cubic((t - (t_design - 0.05)) / 0.28), 1 - eo_cubic((t - (t_visible + 0.12)) / 0.2))
    if st > 0.002:                                              # the timeline slides up from below
        y0 = int(round(1662 + 240 * (1 - eo_cubic((t - (t_design - 0.05)) / 0.28))))
        ys, ye = max(0, y0), min(H, y0 + SH)
        if ye > ys:
            a2 = STRIP_A[ys - y0:ye - y0] * st
            out[ys:ye, 70:70 + SW] = out[ys:ye, 70:70 + SW] * (1 - a2) + STRIP_RGB[ys - y0:ye - y0] * a2
            ov = out.copy(); P = lambda x, y: (int(round(x * 16)), int(round(y * 16)))
            for kt, kp, row in zip(KF_T, KF_POP, ROWS):
                sc = eo_cubic((t - kp) / 0.13)
                if sc <= 0: continue
                cx, cyk, rr = 70 + ph_x(kt), y0 + row, 11 * sc
                pts = np.array([P(cx, cyk - rr), P(cx + rr, cyk), P(cx, cyk + rr), P(cx - rr, cyk)], np.int32)
                fired = t >= kt
                cv2.fillPoly(ov, [pts], (250, 250, 250) if fired else PINK, cv2.LINE_AA, 4)
                if fired: cv2.polylines(ov, [pts], True, PINK, 2, cv2.LINE_AA, 4)
            x = 70 + ph_x(t)
            cv2.line(ov, P(x, y0 + 12), P(x, y0 + SH - 10), PINK, 2, cv2.LINE_AA, 4)
            cv2.circle(ov, P(x, y0 + 14), 7 * 16, PINK, -1, cv2.LINE_AA, 4)
            out = out * (1 - st) + ov * st
    return np.clip(out, 0, 255).astype(np.uint8)


def bars(img, t):
    if t < 0.9: p = eo_quint(t / 0.9)                          # opens from the centre: very fast, then slow
    elif t >= T_CLOSE: p = 1 - ei_cubic((t - T_CLOSE) / 0.33)
    else: return img
    if p >= 1: return img
    vis = np.clip(960 * p - np.abs(YY - 960) + 0.5, 0, 1)
    return (img.astype(np.float32) * vis[..., None]).astype(np.uint8)


layers = rc.layers(plan, style, W, H)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        "-movflags", "+faststart", f"{E}/build/tmp/video.mp4"], stdin=subprocess.PIPE)
k = 0
for (c, f, f0, f1, s), t0 in zip(SEGS, TL0):
    for fr in reader(f, f0, f1, s):
        t = k / FPS
        if F_TRANSEPT[0] <= k < F_TRANSEPT[1]:
            u = (k - F_TRANSEPT[0]) / (F_TRANSEPT[1] - F_TRANSEPT[0])
            base = window(IMG_T, 1236, 683, 1050 / (1 + 0.07 * u))
        elif F_PALACE[0] <= k < F_PALACE[1]:
            base = palace((k - F_PALACE[0]) / 15)
        elif F_MACH[0] <= k < F_MACH[1]:
            u = (k - F_MACH[0]) / (F_MACH[1] - F_MACH[0])
            base = window(IMG_M, 640, 386, 740 / (1 + 0.06 * u))
        elif c == "7513":
            base = canvas(fr, t)
        else:
            base = fr
        if k in NEG: base = 255 - base
        out = bars(rc.finished_frame(base, k, layers, style, FPS), t)
        enc.stdin.write(np.ascontiguousarray(out).tobytes()); k += 1
    log(f"  frames {k}/{N}")
black = np.zeros((H, W, 3), np.uint8).tobytes()
while k < N: enc.stdin.write(black); k += 1
enc.stdin.close(); enc.wait()
dst = f"{E}/out/crystal_palace_FINAL.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", f"{E}/build/tmp/video.mp4", "-i", f"{E}/build/tmp/final.wav", "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", dst], check=True)
json.dump(dict(frames=N, fps=FPS, T2=T2, song0=SONG0, segments=[dict(clip=s[0], src=[s[2], s[3]], tl=t0) for s, t0 in zip(SEGS, TL0)],
               transept=F_TRANSEPT, palace=F_PALACE, machinery=F_MACH, md=[MD_IN, MD_OUT], close=T_CLOSE, neg=sorted(NEG),
               voice_gain_db=g_voice, music_gain_db=g_mus, master_lufs=L), open(f"{E}/build/edl.json", "w"), indent=1)
log("done", dst)
