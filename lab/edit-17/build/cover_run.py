"""Cover for edit-17 with the skill's cover.py (client cover style: cut-out speaker, dark backdrop, vignette, fade,
white + red Montserrat lines). The subject mask comes from BiRefNet-lite (rembg is not installed here;
lab/edit-14/build/seg.py), choked and softened as cover.py does.
Client: "dont colorgrade my face": the speaker is kept exactly as filmed (no relight: no black point, contrast or
saturation change; no neck shade). The only touch is the SCULPT.json's soft shade under the cheekbones (luminance
only, for the hollow cheeks the client asked for). The SCULPT's "chin" replaces head_box's guess (the hand beside the
chin widens the mask, so head_box put the chin at the mouth and the fade started across the face).
SCULPT coordinates are source pixels; "px_scale" scales the blur radii (1.0 = a 2160 px wide frame, as edit-15).
Optional SCULPT keys for the cut-out's edge: "mask_choke" (MinFilter size, default 5), "mask_blur" (default 3),
"mask_gamma" (alpha exponent, default 2.0 = cover.py's tight edge); lower values keep more of the hair;
"mask_guided" ([radius, eps]: a guided filter on the alpha with the frame as guide, so the edge follows the strands).
    venv-qc/bin/python -I build/cover_run.py FRAME.png OUT_DIR SCULPT.json --white "..." --red "..."
"""
import json
import sys
import cv2
import numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, "/home/user/SocialMediaMarketingSkill/social-video-editor/scripts")
sys.path.insert(0, "/home/user/SocialMediaMarketingSkill/lab/edit-14/build")
import cover, seg                                           # noqa: E402


def _guided(I, p, r, eps):
    """He et al.'s guided filter: p (the alpha) takes on the edges of I (the frame's luminance) within radius r."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)
    mI, mp = box(I), box(p); a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps); b = mp - a * mI
    return box(a) * I + box(b)


def subject_mask(im):
    """BiRefNet alpha, choked (MinFilter) and softened as cover.py does; the SCULPT can loosen both ("mask_choke",
    "mask_blur") to keep the hair's own outline (client, edit-18: the cut-out made the head too round)."""
    bgr = np.asarray(im.convert("RGB"))[..., ::-1].copy()
    m = seg.seg(bgr, lift=True)
    if "mask_guided" in SPEC:                         # [radius px, eps]: the alpha follows the strands at the hair's edge
        r, eps = SPEC["mask_guided"]
        m = np.clip(_guided(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255, m.astype(np.float32), int(r), eps), 0, 1)
    mi = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
    choke = SPEC.get("mask_choke", 5)
    if choke > 1: mi = mi.filter(ImageFilter.MinFilter(choke))
    mi = mi.filter(ImageFilter.GaussianBlur(SPEC.get("mask_blur", 3)))
    return np.asarray(mi).astype(np.float32) / 255


def _ell(shape, c, axes, angle, sigma):
    m = np.zeros(shape, np.float32)
    cv2.ellipse(m, (int(c[0]), int(c[1])), (int(axes[0]), int(axes[1])), angle, 0, 360, 1.0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), sigma)


def sculpt(y, spec):
    h, w = y.shape[:2]; k = spec.get("px_scale", 1.0)
    lum = y @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    fx, fy, fa, fb, fang = spec["face"]
    face = _ell((h, w), (fx, fy), (fa, fb), fang, 60 * k)
    band = cv2.GaussianBlur(lum, (0, 0), 8 * k) - cv2.GaussianBlur(lum, (0, 0), 60 * k)
    gain = 1 + spec["structure"] * band * face / np.maximum(lum, 0.05)
    rows = np.arange(h, dtype=np.float32)[:, None]
    for b in spec["burn"]:
        m = _ell((h, w), b["c"], b["axes"], b["angle"], b["sigma"])
        if "y_max" in b: m *= np.clip((b["y_max"] - rows) / (30 * k), 0, 1)
        gain *= 1 - b["amount"] * m
    for d in spec.get("dodge", []):
        gain *= 1 + d["amount"] * _ell((h, w), d["c"], d["axes"], d["angle"], d["sigma"])
    return np.clip(y * gain[..., None], 0, 1)


def natural_canvas(x, args):
    """cover.speaker_canvas with the speaker as filmed: no relight, no neck shade, the chin from the SCULPT."""
    mask = cover.subject_mask(Image.fromarray((x * 255).astype(np.uint8)))
    top, _, cx = cover.head_box(mask)
    chin = SPEC["chin"]
    m = mask ** SPEC.get("mask_gamma", 2.0)           # 2.0: tight edge (cover.py); lower keeps more of the hair's wisps
    hh, ww = x.shape[:2]
    gy, gx = np.mgrid[:hh, :ww].astype(np.float32)
    glow = np.exp(-(((gx - cx) / (0.55 * ww)) ** 2 + ((gy - top - 0.35 * (chin - top)) / (0.30 * hh)) ** 2))
    back = cover.backdrop(x) * 0.75 + glow[..., None] * np.array([0.022, 0.034, 0.048], np.float32)
    subj = sculpt(x, SPEC)
    core = (mask > 0.97).astype(np.float32)[..., None]                       # edge decontamination, as cover.py
    fill = cover._blur(subj * core, 24) / np.maximum(cover._blur(np.repeat(core, 3, 2), 24), 1e-3)
    w_edge = np.clip((0.97 - mask) / 0.6, 0, 1)[..., None]
    subj = subj * (1 - w_edge) + fill * w_edge
    comp = subj * m[..., None] + back * (1 - m[..., None])
    crop_w = x.shape[1] / args.zoom; crop_h = crop_w * cover.OH / cover.OW    # framing, as cover.py
    y_top = top - args.head_top * crop_h
    x_left = (x.shape[1] - crop_w) / 2 if args.zoom == 1.0 else cx - crop_w / 2
    full_h = crop_h * 1920 / 1440
    fy0 = y_top - (full_h - crop_h) / 2
    pad_b = int(max(0, fy0 + full_h - comp.shape[0])) + 2
    pad_t = int(max(0, -fy0)) + 2
    comp = np.concatenate([np.repeat(comp[:1], pad_t, 0), comp, np.repeat(comp[-1:], pad_b, 0)], axis=0)
    img = Image.fromarray((comp * 255 + 0.5).astype(np.uint8))
    box = (x_left, fy0 + pad_t, x_left + crop_w, fy0 + pad_t + full_h)
    out = np.asarray(img.resize((1080, 1920), Image.LANCZOS, box=box)).astype(np.float32) / 255
    chin_y = 240 + (args.head_top + (chin - top) / crop_h) * 1440
    return out, chin_y - 0.04 * 1440, f"head {top}-{chin}px (chin from the sculpt; face as filmed)"


cover.subject_mask = subject_mask
frame, out_dir, spec_path, rest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
SPEC = json.load(open(spec_path))
cover.speaker_canvas = natural_canvas
sys.argv = ["cover.py", frame, out_dir, *rest]
cover.main()
