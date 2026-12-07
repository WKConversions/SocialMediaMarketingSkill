"""edit-18: the UPS route-optimization reel (eight takes, four parts) in the client's Prime style, as edit-17.

    venv-qc/bin/python -I build/edit.py                    ->  out/ups_automation_FINAL.mp4
    venv-qc/bin/python -I build/edit.py --audio            ->  sound only, remuxed with the rendered build/tmp/video.mp4
    venv-qc/bin/python -I build/edit.py --stills OUT k,k   ->  OUT/still_kkkk.png (picture only, for checks)

Parts (the script): the hook (IMG_7651), the method (7652), the results (7653-7656, one sentence over four takes), the
call to action (7657-7658). Unscripted words are cut: "So" before "How", "Then" before "comment". "How" is on the hook's
first frame, so that frame is held for 4 frames while the black opens (the first shutter needs the room).
Picture (client: mostly just the speaker; the video never slides or shrinks; only minimal pop-ins like a logo): the
speaker full frame as filmed (no grade), dead air trimmed to ~0.1 s, Prime captions (the pipeline's typesetter,
Difference blend, emphasis words with punch-in). Hook: the black frame opens from the centre (0.9 s ease-out). Pop-ins
in the lower third: the UPS logo on "UPS", three small outcome chips as they are named (fuel down, KPIs up, costs
down). Negative flash frames on the cuts; the jump cuts inside the results sentence and before "comment" alternate the
view (gentle 1.08 crop); the frame closes again at the end so the reel loops.
Logo: brand/ups/logo.png (Wikimedia Commons render of United_Parcel_Service_logo_2014.svg; not in git).
Sound: a gentle vocal rider (2:1) lifts quiet syllables and sentence tails, voice -15 LUFS; the client's camera
shutter ONLY on the first caption of each part (4 uses), no hits; a whoosh on the frame opening and closing; each
pop-in gets a light pop from a sound library (Mixkit #3005, sfx/mixkit-3005/source.json), ~8 dB under the voice; the
client's track (audio only, from edit-17) placed so its hit at 11.693 s lands on the method's first frame; music ~8 dB
under the voice (client: at 10 dB the voice was too dominant), up in pauses and on the hit, ducked a little more under
any word it would crowd (each word >= 6 dB over it, K-weighted, at most 3 dB), fade over the last 1.2 s; master -14 LUFS
through a latency-compensated limiter.
"""
import dataclasses, json, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

E = "/home/user/SocialMediaMarketingSkill/lab/edit-18"
SK = "/home/user/SocialMediaMarketingSkill/social-video-editor"
LAB = "/home/user/SocialMediaMarketingSkill/lab"
sys.path.insert(0, f"{SK}/scripts")
import plan as planmod, render_captions as rc, sfx as sfxmod          # noqa: E402
from common import load_style, first_frame                            # noqa: E402

STILLS = sys.argv[sys.argv.index("--stills") + 1:sys.argv.index("--stills") + 3] if "--stills" in sys.argv else None
FPS, W, H, SR = 30, 1080, 1920, 48000
# (clip, file, source start (s), frames, view crop, resample): speech +-0.1 s (frame-aligned starts on the 30 fps takes)
SEGS = [("7651", f"{E}/src/IMG_7651.mov", 24 / FPS, 124, 1.0, False),      # hook; starts on "How" ("So" cut)
        ("7652", f"{E}/src/IMG_7652.mov", 5 / FPS, 128, 1.0, False),       # method
        ("7653", f"{E}/src/IMG_7653.mov", 7 / FPS, 73, 1.0, False),        # results: four takes, alternating view
        ("7654", f"{E}/src/IMG_7654.mov", 4 / FPS, 74, 1.08, False),
        ("7655", f"{E}/src/IMG_7655.mov", 0.0, 65, 1.0, True),             # 29 fps VFR take: sampled on 30 fps
        ("7656", f"{E}/src/IMG_7656.mov", 5 / FPS, 63, 1.08, False),
        ("7657", f"{E}/src/IMG_7657.mov", 1 / FPS, 69, 1.0, False),        # call to action
        ("7658", f"{E}/src/IMG_7658.mov", 9 / FPS, 39, 1.08, False)]       # starts on "comment" ("Then" cut)
LEAD = 4                                                             # the first frame held while the black opens: "How"
TL0 = (LEAD + np.cumsum([0] + [s[3] for s in SEGS])).tolist()        # is on the take's first frame, so this gives the
CLIP_F = TL0[:-1]                                                    # first frame of each take (shutter room, as edit-17)
FRAG_F = [TL0[0], TL0[1], TL0[2], TL0[6]]                            # first frame of each part (shutter)
END_SPEECH = TL0[-1]
N = END_SPEECH + 15                                                  # 0.5 s of black after the frame closes
T2 = TL0[1] / FPS                                                    # the method's first frame (s)
SONG_HIT = 11.693                                                    # the track's hit (attack start, measured)
SONG0 = SONG_HIT - T2                                                # song time at video t = 0
VOICE_TRIM_DB = -2.0                                                 # client: voice 2 dB lower, nothing else changed
os.makedirs(f"{E}/build/tmp", exist_ok=True); os.makedirs(f"{E}/out", exist_ok=True)
log = lambda *a: print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ helpers
def eo_quint(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 5
def eo_cubic(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ei_cubic(x): x = min(max(x, 0.0), 1.0); return x ** 3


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


# ------------------------------------------------------------------------------------------------ 1. words -> plan
WJ = json.load(open(f"{E}/src/words.json"))
words = []
KEEP = {"7651": slice(1, None), "7653": slice(0, 4), "7654": slice(0, 4), "7658": slice(1, None)}   # "So"/"Then"; inventions
for clip in [s[0] for s in SEGS]:
    src = next(s[1] for s in SEGS if s[0] == clip)
    segs = speech_segments(decode(src, 1))
    ws = []
    for s, e, w in WJ[clip]:                                          # "decision" + "-making." -> one word
        if w.startswith("-") and ws: ws[-1][1], ws[-1][2] = e, ws[-1][2] + w
        else: ws.append([s, e, w])
    for k, (s, e, w) in enumerate(ws):           # Whisper starts phrases early: the first word of each speech run
        first = next((sg for sg in segs if sg[0] < e - 0.05 and sg[1] > s and (k == 0 or ws[k - 1][1] <= sg[0] + 0.06)), None)
        ws[k][0] = first[0] if first else min(s + 0.03, e - 0.06)        # starts where the voice does
    ws = ws[KEEP.get(clip, slice(None))]
    for (c, f, s0, n, _, _), t0 in zip(SEGS, TL0):
        if c != clip: continue
        for s, e, w in ws:
            if s0 <= s < s0 + n / FPS:
                words.append(dict(word=w, start=round(t0 / FPS + s - s0, 3), end=round(min(t0 / FPS + e - s0, (t0 + n) / FPS), 3), score=1.0))
style = load_style("prime")


class _Clip:
    fps, n_frames = FPS, N
    def to_dict(self): return dict(fps=FPS, frames=N, width=W, height=H, source="edit-18 timeline")


plan = planmod.build(words, "en", " ".join(w["word"] for w in words), style, "prime", _Clip(),
                     emphasis=["miles", "optimization", "workflows", "scale", "automate"])
cuts = [t / FPS for t in TL0[1:-1]]                              # a caption never spans two clips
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
FIRST_CAPS = [next(c for c in plan["captions"] if c["words"][0]["start"] >= f / FPS - 1e-6) for f in FRAG_F]
for c in plan["captions"]:
    log(f"  {c['start']:6.2f}  f{first_frame(c['start'], FPS):3d}  {c['class']:6s} {c['text']}{'   <- shutter' if c in FIRST_CAPS else ''}")
if plan.get("problems"): log("  PLAN PROBLEMS:", plan["problems"])
def wt(word, after=0.0): return next(w["start"] for w in words if w["word"].strip(".,?!-").lower() == word and w["start"] >= after - 1e-6)
def cap_t(word, after=0.0): return first_frame(planmod.caption_start(wt(word, after), 1, FPS), FPS) / FPS   # its caption frame


# ------------------------------------------------------------------------------------------------ 2. events
T_F3, T_F4 = TL0[2] / FPS, TL0[6] / FPS                          # the results' and the call to action's first frames
POP_UPS = (cap_t("ups"), cap_t("million"))                       # (in, out): through "UPS eliminate 100"
CHIP_T = [cap_t("fuel", T_F3), cap_t("kpis", T_F3), cap_t("costs", T_F3)]
CHIP_OUT = T_F4 - 0.15                                           # the chips leave just before the call to action
T_CLOSE = END_SPEECH / FPS - 0.34                                # after "below." the frame closes over 0.33 s
NEG = {TL0[1], TL0[1] + 1, *TL0[2:-1]}
log(f"  T2 {T2:.3f} (song0 {SONG0:.3f})  ups {POP_UPS[0]:.2f}-{POP_UPS[1]:.2f}  "
    f"chips {[round(t, 2) for t in CHIP_T]}-{CHIP_OUT:.2f}  close {T_CLOSE:.2f}  frames {N}")


# ------------------------------------------------------------------------------------------------ 3. sound
def kweight(x):
    """BS.1770 K-weighting (pre-filter shelf + RLB high-pass) at 48 kHz: 'how loud it sounds', not raw RMS."""
    from scipy.signal import lfilter
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585], x)
    return lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], y)


def level_db(x, win=0.1):
    """K-weighted level per 10 ms hop over a centred window (dB); stereo: the mean power of the two channels."""
    hop = SR // 100; n = len(x) // hop + 1
    chans = [x] if x.ndim == 1 else [x[:, c] for c in range(x.shape[1])]
    e = np.mean([(np.pad(kweight(c), (0, n * hop - len(c))) ** 2).reshape(n, hop).mean(1) for c in chans], 0)
    k = max(1, int(round(win * 100))); e = np.convolve(e, np.ones(k) / k, "same")
    return 10 * np.log10(e + 1e-12)


def ride(voice, ratio=3.0, up=16.0, down=4.0):
    """A vocal rider: quiet syllables and sentence tails (client: 'potential bookings' was inaudible) come up toward the
    phrase level, the loudest come down a little; only inside words, so breaths and room tone in the gaps stay put."""
    hop = SR // 100; L = level_db(voice); n = len(L); tt = np.arange(n) / 100
    inw = np.zeros(n, bool)
    for w in words: inw[(tt >= w["start"] - 0.03) & (tt <= w["end"] + 0.03)] = True
    floor = np.percentile(L, 5); sp = inw & (L > floor + 12)
    T = np.percentile(L[sp], 70)
    want = np.where(sp, np.clip((T - L) * (1 - 1 / ratio), -down, up), np.nan)
    idx = np.where(sp)[0]; near = idx[np.clip(np.searchsorted(idx, np.arange(n)), 0, len(idx) - 1)]
    near2 = idx[np.clip(np.searchsorted(idx, np.arange(n)) - 1, 0, len(idx) - 1)]
    pick = np.where(np.abs(near - np.arange(n)) < np.abs(near2 - np.arange(n)), near, near2)
    want = np.where(sp, want, np.where(np.abs(pick - np.arange(n)) <= 8, want[pick], 0.0))   # gaps: hold 80 ms, then 0
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(want, 7, mode="nearest")                                   # look-ahead: down before a loud onset
    h = np.hanning(11); g = np.convolve(g, h / h.sum(), "same")
    log(f"  rider: target {T:.1f} dB (K), floor {floor:.1f}; gain {g[sp].min():+.1f} .. {g[sp].max():+.1f} dB")
    return voice * (10 ** (np.interp(np.arange(len(voice)) / SR, tt, g) / 20)).astype(np.float32)


def build_sound():
    log("sound ...")
    voice = np.zeros(int(round(N / FPS * SR)), np.float32)
    for (c, f, s0, n, _, _), t0 in zip(SEGS, TL0):
        d = n / FPS
        raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{s0:.6f}", "-t", f"{d + 0.05:.6f}", "-i", f, "-vn", "-ac", "1", "-ar", str(SR),
                              "-af", "asetpts=PTS-STARTPTS,highpass=f=80", "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32).copy(); m = int(round(d * SR))
        x = x[:m] if len(x) >= m else np.pad(x, (0, m - len(x)))
        fi, fo = int(0.005 * SR), int(0.03 * SR)
        x[:fi] *= np.linspace(0, 1, fi) ** 2; x[-fo:] *= np.linspace(1, 0, fo) ** 2
        i0 = int(round(t0 / FPS * SR)); voice[i0:i0 + m] = x
    voice = ride(voice, ratio=2.0, up=10.0, down=3.0)                # gentler than edit-17 (client: voice too dominant)
    g_voice = -15.0 - lufs(np.stack([voice, voice], 1))
    voice *= 10 ** (g_voice / 20)
    log(f"  voice gain {g_voice:+.1f} dB")
    n_s = len(voice)
    fx = np.zeros((n_s, 2), np.float32)
    shutter, anchor = sfxmod.load_shutter(style["sfx"]["shutter"], SR)
    shut = []
    for c in FIRST_CAPS:                                         # the shutter only where a fragment starts
        f = first_frame(c["start"], FPS); i = sfxmod.frame_sample(f, FPS, SR); sh = c["sfx"]["shutter"]
        snd, peak = sfxmod.repitch(shutter, sh["pitch"], anchor)
        sfxmod.place(fx, snd, i - peak, sh["gain_db"], sh["pan"])    # its biggest wave on the caption's first frame
        shut.append(dict(text=c["text"], frame=f, peak_sample=i))

    def add_fx(path, t_peak, gain_db, peak="env"):
        s = decode(path, 2); s = s / (np.abs(s).max() + 1e-9)
        env = np.convolve(np.abs(s).mean(1), np.ones(480) / 480, "same")
        p = int(np.argmax(env)) if peak == "env" else int(np.argmax(np.abs(s).mean(1) > 0.1 * np.abs(s).max()))
        i0 = int(round(t_peak * SR)) - p
        a, b = max(0, i0), min(n_s, i0 + len(s))
        if b > a: fx[a:b] += s[a - i0:b - i0] * 10 ** (gain_db / 20)

    M3 = f"{LAB}/marsops-03/sfx"
    WH_FAST = f"{M3}/mixkit-2607-fast-air-woosh/mixkit-2607-fast-air-woosh.wav"
    WH_AIR = f"{M3}/mixkit-1489-air-woosh/mixkit-1489-air-woosh.wav"
    CLICK = f"{M3}/mixkit-2577-interface-device-click/mixkit-2577-interface-device-click.wav"
    add_fx(WH_FAST, 0.14, -17)                                   # the frame opens
    POP = f"{E}/sfx/mixkit-3005/mixkit-3005.wav"                    # Mixkit #3005 "Explainer video pops whoosh light pop"
    for t in [POP_UPS[0], *CHIP_T]: add_fx(POP, t + 0.03, -13)       # pop-ins: a light, airy pop ~8 dB under the voice
    add_fx(WH_AIR, T_CLOSE + 0.30, -20)                          # the frame closes

    song = decode(f"{LAB}/edit-17/music/track.wav", 2)
    i0 = int(round(SONG0 * SR))
    mus = song[i0:i0 + n_s].copy(); mus = np.pad(mus, ((0, n_s - len(mus)), (0, 0)))
    fin_n = int(0.3 * SR); mus[:fin_n] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(fin_n) / fin_n))[:, None]
    ih = int(round(SONG_HIT * SR))
    g_mus = (-15.0 - 8.0) - lufs(song[ih:ih + (n_s - int(round(T2 * SR)))])    # client: voice too dominant at 10 dB under
    hop = SR // 100; n10 = n_s // hop + 1; tt = np.arange(n10) / 100
    vr = np.pad(voice, (0, n10 * hop - n_s))[:n10 * hop].reshape(n10, hop)
    vdb = 20 * np.log10(np.sqrt((vr ** 2).mean(1)) + 1e-9); act = (vdb > vdb.max() - 32).astype(float)
    sm = np.zeros(n10); a_att, a_rel = 1 - np.exp(-1 / 3), 1 - np.exp(-1 / 30)
    for i in range(1, n10): sm[i] = sm[i - 1] + (act[i] - sm[i - 1]) * (a_att if act[i] > sm[i - 1] else a_rel)
    auto = 3.0 * (1 - sm)                                        # up in the pauses (gentle duck under the voice)

    def bump(t0, t1, db, r=0.3):
        up = np.clip((tt - (t0 - r)) / r, 0, 1); dn = np.clip(((t1 + r) - tt) / r, 0, 1)
        return db * (0.5 - 0.5 * np.cos(np.pi * np.minimum(up, dn)))

    t_end = max(w["end"] for w in words)
    auto += bump(T2 - 0.01, T2 + 0.30, 3.0, r=0.06) + bump(t_end + 0.1, N / FPS + 1, 3.0)
    # every word at least 6 dB (K-weighted) over the music under it: duck further where it is not (at most 3 dB)
    Lv, Lm = level_db(voice), level_db(mus)
    duck = np.zeros(n10)
    for w in words:
        sel = (tt >= w["start"]) & (tt <= max(w["end"], w["start"] + 0.12))
        v_w = np.percentile(Lv[sel], 80); m_w = 10 * np.log10(np.mean(10 ** ((Lm[sel] + g_mus + auto[sel]) / 10)))
        d = float(np.clip(6.0 - (v_w - m_w), 0, 3))
        if d > 0: duck[(tt >= w["start"] - 0.06) & (tt <= w["end"] + 0.06)] = np.maximum(duck[(tt >= w["start"] - 0.06) & (tt <= w["end"] + 0.06)], d)
    from scipy.ndimage import maximum_filter1d
    hd = np.hanning(21); duck = np.convolve(maximum_filter1d(duck, 11), hd / hd.sum(), "same")
    auto -= duck
    margins = []
    for w in words:
        sel = (tt >= w["start"]) & (tt <= max(w["end"], w["start"] + 0.12))
        margins.append((np.percentile(Lv[sel], 80) - 10 * np.log10(np.mean(10 ** ((Lm[sel] + g_mus + auto[sel]) / 10))), w["word"], w["start"]))
    log("  voice over music (K, dB), lowest words: " + ", ".join(f"{wd} {m:.1f}" for m, wd, _ in sorted(margins)[:6]))
    gain = 10 ** ((g_mus + np.interp(np.arange(n_s) / SR, tt, auto)) / 20)
    tf = np.arange(n_s) / SR; fade0 = N / FPS - 1.2
    gain *= np.where(tf < fade0, 1.0, 0.5 + 0.5 * np.cos(np.pi * np.clip((tf - fade0) / 1.2, 0, 1)))
    mus *= gain[:, None].astype(np.float32)
    log(f"  music base gain {g_mus:+.1f} dB")
    mix_ref = np.stack([voice, voice], 1) + fx + mus             # the mix the master gain is set on (-14 LUFS)
    g_mix = -14.0 - lufs(mix_ref)

    def master(m, g):
        p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                            "-af", f"volume={g:.2f}dB,alimiter=limit=0.79:level=false:latency=1", "-f", "f32le", "-"],
                           input=np.ascontiguousarray(m, np.float32).tobytes(), capture_output=True, check=True)
        return np.frombuffer(p.stdout, np.float32).reshape(-1, 2)

    L = lufs(master(mix_ref, g_mix))
    if abs(L + 14.0) > 0.3: g_mix += -14.0 - L
    # client: "my voice is too loud, just lower it by 2": the voice alone 2 dB down after everything is set; music,
    # pops and the master gain stay exactly as delivered (so the master ends up below -14 LUFS)
    vt = voice * 10 ** (VOICE_TRIM_DB / 20)
    fin = master(np.stack([vt, vt], 1) + fx + mus, g_mix); L = lufs(fin)
    fin = np.pad(fin, ((0, max(0, n_s - len(fin))), (0, 0)))[:n_s]
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_s16le", f"{E}/build/tmp/final.wav"],
                   input=np.ascontiguousarray(fin, np.float32).tobytes(), check=True)
    sv, smu = lufs(np.stack([voice, voice], 1)), lufs(mus[int(T2 * SR):])
    log(f"  master {L:.1f} LUFS; stems: voice {sv:.1f}, music {smu:.1f} LUFS (from the hit)")
    return dict(voice_gain_db=g_voice, voice_trim_db=VOICE_TRIM_DB, music_gain_db=g_mus, master_lufs=L, voice_lufs=sv, music_lufs=smu, shutters=shut)


# ------------------------------------------------------------------------------------------------ 4. picture: pop-ins
FONT = f"{SK}/assets/fonts/inter/Inter-Variable.ttf"
SS = 2
_fonts = {}


def font(px, wght):
    if (px, wght) not in _fonts:
        f = ImageFont.truetype(FONT, px, layout_engine=ImageFont.Layout.RAQM)
        try: f.set_variation_by_axes([32, wght])
        except Exception: pass
        _fonts[px, wght] = f
    return _fonts[px, wght]


def finish(im, shadow=(0.42, 16, 10)):
    """A 2x RGBA PIL image -> premultiplied (h, w, 4) float32 at 1x with a soft drop shadow."""
    a = np.asarray(im).astype(np.float32) / 255
    w2, h2 = im.width // SS, im.height // SS
    pm = cv2.resize(a[..., :3] * a[..., 3:], (w2, h2), interpolation=cv2.INTER_AREA)
    al = cv2.resize(a[..., 3], (w2, h2), interpolation=cv2.INTER_AREA)
    op, blur, dy = shadow
    sh = cv2.GaussianBlur(np.roll(al, dy, axis=0), (0, 0), blur) * op
    return np.dstack([pm, al + sh * (1 - al)]).astype(np.float32)


def logo_badge(path, logo_w, pad_x=40, pad_y=34, r=30, margin=40):
    """The logo on a white rounded badge."""
    lg = Image.open(path).convert("RGBA")
    lw, lh = logo_w * SS, int(round(logo_w * lg.height / lg.width)) * SS
    lg = lg.resize((lw, lh), Image.LANCZOS)
    bw, bh = lw + 2 * pad_x * SS, lh + 2 * pad_y * SS
    im = Image.new("RGBA", (bw + 2 * margin * SS, bh + 2 * margin * SS), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle((margin * SS, margin * SS, margin * SS + bw, margin * SS + bh), radius=r * SS, fill=(255, 255, 255, 255))
    im.alpha_composite(lg, ((margin + pad_x) * SS, (margin + pad_y) * SS))
    return finish(im)


CHIP_H, CHIP_GAP, CHIP_PX = 92, 18, 40
CHIPS = [("Fuel", -1), ("KPIs", 1), ("Costs", -1)]
GREEN, INK = (34, 197, 94, 255), (24, 24, 27, 255)


def chip(label, up, margin=30):
    f = font(CHIP_PX * SS, 750)
    tw = ImageDraw.Draw(Image.new("L", (1, 1))).textlength(label, font=f) / SS
    w = int(round(28 + tw + 18 + 30 + 26))                       # padding, text, gap, arrow, padding
    im = Image.new("RGBA", ((w + 2 * margin) * SS, (CHIP_H + 2 * margin) * SS), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    o = margin * SS; cy = o + CHIP_H / 2 * SS
    d.rounded_rectangle((o, o, o + w * SS, o + CHIP_H * SS), radius=CHIP_H / 2 * SS, fill=(255, 255, 255, 255))
    d.text((o + 28 * SS, cy), label, font=f, fill=INK, anchor="lm")
    ax = o + (28 + tw + 18 + 15) * SS; s = SS
    if up > 0:
        d.polygon([(ax, cy - 22 * s), (ax + 16 * s, cy - 2 * s), (ax - 16 * s, cy - 2 * s)], fill=GREEN)
        d.rounded_rectangle((ax - 5 * s, cy - 6 * s, ax + 5 * s, cy + 20 * s), radius=2 * s, fill=GREEN)
    else:
        d.polygon([(ax, cy + 22 * s), (ax + 16 * s, cy + 2 * s), (ax - 16 * s, cy + 2 * s)], fill=GREEN)
        d.rounded_rectangle((ax - 5 * s, cy - 20 * s, ax + 5 * s, cy + 6 * s), radius=2 * s, fill=GREEN)
    return finish(im, (0.4, 14, 8)), w


def put(out, spr, cx, cy, s, alpha):
    """Composite a premultiplied sprite centred on (cx, cy), scaled s about its centre, at opacity alpha."""
    if alpha <= 0.003: return
    h, w = spr.shape[:2]
    M = np.float32([[s, 0, cx - s * w / 2], [0, s, cy - s * h / 2]])
    x0, y0 = max(int(np.floor(cx - s * w / 2)), 0), max(int(np.floor(cy - s * h / 2)), 0)
    x1, y1 = min(int(np.ceil(cx + s * w / 2)), W), min(int(np.ceil(cy + s * h / 2)), H)
    if x1 <= x0 or y1 <= y0: return
    M[0, 2] -= x0; M[1, 2] -= y0
    wp = cv2.warpAffine(spr, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = wp[..., 3:4] * alpha
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + wp[..., :3] * (255 * alpha)


def pop(t, t_in, t_out):
    """Scale and opacity of a pop-in: in over 0.16 s (0.6 -> 1, ease-out), out over 0.12 s (1 -> 0.85, fading)."""
    if t < t_in or t >= t_out + 0.12: return None
    if t < t_out:
        e = eo_quint((t - t_in) / 0.16); return 0.6 + 0.4 * e, min(1.0, (t - t_in) / 0.08)
    u = ei_cubic((t - t_out) / 0.12); return 1.0 - 0.15 * u, 1.0 - u


POP_Y = 1390                                                     # lower third, over the sweater, clear of the face
LOGO_U = logo_badge(f"{E}/brand/ups/logo.png", 150, pad_x=36, pad_y=28)   # the shield is taller than wide
CHIP_SPR = [chip(lb, up) for lb, up in CHIPS]
_tot = sum(w for _, w in CHIP_SPR) + CHIP_GAP * (len(CHIP_SPR) - 1)
CHIP_X, _x = [], (W - _tot) / 2
for _, w in CHIP_SPR: CHIP_X.append(_x + w / 2); _x += w + CHIP_GAP


def draw_pops(out, t):
    p = pop(t, *POP_UPS)
    if p: put(out, LOGO_U, W / 2, POP_Y, *p)
    for (spr, _), x, t_in in zip(CHIP_SPR, CHIP_X, CHIP_T):
        p = pop(t, t_in, CHIP_OUT)
        if p: put(out, spr, x, POP_Y, *p)


def any_pop(t):
    return any(pop(t, a, b) for a, b in (POP_UPS, *[(c, CHIP_OUT) for c in CHIP_T]))


# ------------------------------------------------------------------------------------------------ 5. picture: frames
YY = (np.arange(H, dtype=np.float32) + 0.5)[:, None]


def bars(img, t):
    if t < 0.9: p = eo_quint(t / 0.9)                            # opens from the centre: very fast, then slow
    elif t >= T_CLOSE: p = 1 - ei_cubic((t - T_CLOSE) / 0.33)
    else: return img
    if p >= 1: return img
    vis = np.clip(960 * p - np.abs(YY - 960) + 0.5, 0, 1)
    return (img.astype(np.float32) * vis[..., None]).astype(np.uint8)


def reader(src, s0, n, crop, resample):
    cf = f"crop=trunc(iw/{crop}/2)*2:trunc(ih/{crop}/2)*2," if crop != 1.0 else ""
    sc = f"scale={W}:{H}:flags=lanczos:in_color_matrix=bt709:in_range=tv,format=rgb24"
    if resample: args = ["-ss", f"{s0:.6f}", "-i", src, "-frames:v", str(n), "-vf", f"fps={FPS},{cf}{sc}"]
    else: args = ["-ss", f"{s0 - 0.5 / FPS:.6f}", "-i", src, "-frames:v", str(n), "-fps_mode", "passthrough", "-vf", f"{cf}{sc}"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", *args, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    last = None
    for _ in range(n):
        b = p.stdout.read(W * H * 3)
        if len(b) == W * H * 3: last = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        yield last
    p.stdout.close(); p.wait()


def compose(k, fr):
    t = k / FPS
    base = 255 - fr if k in NEG else fr
    ly = rc.visible(layers, k)
    fs = max((f for f in CLIP_F if f <= k), default=0)
    if ly is not None and ly.first >= fs:                        # never a caption of the previous take
        base = rc.finished_frame(base, k, layers, style, FPS)
    if any_pop(t):                                               # pop-ins on top (they never zoom with the punch-in)
        out = base.astype(np.float32); draw_pops(out, t); base = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return bars(base, t)


log("picture ...")
layers = rc.layers(plan, style, W, H)
if STILLS:
    od, ks = STILLS[0], [int(v) for v in STILLS[1].split(",")]
    os.makedirs(od, exist_ok=True)
    for k in ks:
        si = max([j for j in range(len(SEGS)) if TL0[j] <= k], default=0)
        c, f, s0, n, crop, rs = SEGS[si]
        fr = next(reader(f, s0 + max(0, k - TL0[si]) / FPS, 1, crop, rs))
        cv2.imwrite(f"{od}/still_{k:04d}.png", cv2.cvtColor(compose(k, fr), cv2.COLOR_RGB2BGR))
        log(f"  still {k} ({k / FPS:.2f} s)")
    sys.exit(0)

info = build_sound()
if "--audio" in sys.argv:                                        # sound only: keep the rendered picture (build/tmp/video.mp4)
    log("audio only: picture reused")
else:
  enc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        "-movflags", "+faststart", f"{E}/build/tmp/video.mp4"], stdin=subprocess.PIPE)
  k = 0
  first = next(reader(SEGS[0][1], SEGS[0][2], 1, SEGS[0][4], SEGS[0][5]))
  while k < LEAD: enc.stdin.write(np.ascontiguousarray(compose(k, first)).tobytes()); k += 1
  for (c, f, s0, n, crop, rs), t0 in zip(SEGS, TL0):
      for fr in reader(f, s0, n, crop, rs):
          enc.stdin.write(np.ascontiguousarray(compose(k, fr)).tobytes()); k += 1
      log(f"  frames {k}/{N}")
  black = np.zeros((H, W, 3), np.uint8).tobytes()
  while k < N: enc.stdin.write(black); k += 1
  enc.stdin.close(); enc.wait()
dst = f"{E}/out/ups_automation_FINAL.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", f"{E}/build/tmp/video.mp4", "-i", f"{E}/build/tmp/final.wav", "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", dst], check=True)
json.dump(dict(frames=N, fps=FPS, T2=T2, song0=SONG0, song_hit=SONG_HIT, segments=[dict(clip=s[0], src_start=s[2], frames=s[3], tl=t0) for s, t0 in zip(SEGS, TL0)],
               ups=POP_UPS, chips=CHIP_T, chips_out=CHIP_OUT, close=T_CLOSE, neg=sorted(NEG), **info),
          open(f"{E}/build/edl.json", "w"), indent=1)
log("done", dst)
