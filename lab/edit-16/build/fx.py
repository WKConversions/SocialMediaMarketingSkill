"""edit-16: screen blurred (unreadable), JBL glow toned down, 1025 s -> 10 s timelapse.
    venv-qc/bin/python -I build/fx.py test OUT_DIR FRAME.png...   |   venv-qc/bin/python -I build/fx.py render"""
import subprocess, sys
import numpy as np, cv2

E = "/home/user/SocialMediaMarketingSkill/lab/edit-16"
W, H = 608, 1080
SCREEN = np.array([[212, 422], [556, 332], [560, 620], [196, 620]], np.int32)     # static camera: monitor quad + margin
JBL = (456, 514, 570, 772)                                                        # speaker body (x0 y0 x1 y1)
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _mask_poly(pts, feather):
    m = np.zeros((H, W), np.float32); cv2.fillPoly(m, [pts], 1.0, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), feather)


def _mask_rrect(box, r, feather):
    x0, y0, x1, y1 = box; m = np.zeros((H, W), np.float32)
    cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), 1.0, -1); cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), 1.0, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)): cv2.circle(m, (cx, cy), r, 1.0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), feather)


M_JBL = _mask_rrect(JBL, 34, 3)
M_SCR = np.clip(_mask_poly(SCREEN, 4) - M_JBL, 0, 1)[..., None]      # the speaker stands in front of the screen: keep it sharp


def process(rgb):
    x = rgb.astype(np.float32) / 255
    # 1. screen: strong enough that no text or logo can be read, soft enough to still read as a lit screen
    small = cv2.resize(x, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 7)
    x = x * (1 - M_SCR) + blur * M_SCR
    # 2. JBL: the body ~35% dimmer, and the light it throws around (haze, spill on desk and keyboard) taken back in
    #    proportion to how much of each pixel's light comes from the speaker
    lum = x @ LUMA
    core = lum * M_JBL
    glow = 0.65 * cv2.GaussianBlur(core, (0, 0), 28) + 0.35 * cv2.GaussianBlur(core, (0, 0), 85)
    r_halo = np.clip(1.15 * glow / np.maximum(lum, 0.03), 0, 0.55) * (1 - M_JBL)
    r = r_halo + 0.35 * M_JBL
    x = x * (1 - r)[..., None]
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


if sys.argv[1] == "test":
    out = sys.argv[2]
    for p in sys.argv[3:]:
        a = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        b = process(a)
        cv2.imwrite(f"{out}/ba_{p.split('/')[-1]}.jpg", cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_RGB2BGR))
else:
    N, STEP = 300, 102                                                 # 30662 frames -> every 102nd -> 300 frames = 10.0 s
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-i", f"{E}/src/IMG_7603.mp4", "-an", "-vf", f"select=not(mod(n\\,{STEP})),format=rgb24",
                            "-fps_mode", "passthrough", "-frames:v", str(N), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                            "-vf", "scale=1080:1920:flags=lanczos,unsharp=5:5:0.35,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                            "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                            "-color_range", "tv", "-movflags", "+faststart", f"{E}/out/IMG_7603_timelapse_10s.mp4"], stdin=subprocess.PIPE)
    n = 0
    while n < N:
        b = dec.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        enc.stdin.write(process(np.frombuffer(b, np.uint8).reshape(H, W, 3)).tobytes()); n += 1
    enc.stdin.close(); enc.wait(); dec.wait()
    print("frames", n)
