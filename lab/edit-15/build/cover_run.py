"""Cover for edit-15 with the skill's cover.py (client cover style); rembg is not installed here, so the subject
mask comes from BiRefNet-lite (lab/edit-14/build/seg.py), choked and softened the same way cover.py does it.
    venv-qc/bin/python -I build/cover_run.py FRAME.png OUT_DIR [SCULPT.json]
SCULPT.json (optional): light contouring on the speaker for that frame (see build/cover/sculpt_*.json): soft elliptical
burns along the cheek hollows and dodges on the cheekbones, plus a band-pass "structure" boost inside the face ellipse;
everything multiplies the luminance (texture and skin colour stay as filmed)."""
import json
import cv2
import sys
import numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, "/home/user/SocialMediaMarketingSkill/social-video-editor/scripts")
sys.path.insert(0, "/home/user/SocialMediaMarketingSkill/lab/edit-14/build")
import cover, seg                                           # noqa: E402


def subject_mask(im):
    m = seg.seg(np.asarray(im.convert("RGB"))[..., ::-1].copy(), lift=True)
    mi = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(3))
    return np.asarray(mi).astype(np.float32) / 255


cover.subject_mask = subject_mask


def _ell(shape, c, axes, angle, sigma):
    m = np.zeros(shape, np.float32)
    cv2.ellipse(m, (int(c[0]), int(c[1])), (int(axes[0]), int(axes[1])), angle, 0, 360, 1.0, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), sigma)


def sculpt(y, spec):
    h, w = y.shape[:2]
    lum = y @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    fx, fy, fa, fb, fang = spec["face"]
    face = _ell((h, w), (fx, fy), (fa, fb), fang, 60)
    band = cv2.GaussianBlur(lum, (0, 0), 8) - cv2.GaussianBlur(lum, (0, 0), 60)
    gain = 1 + spec["structure"] * band * face / np.maximum(lum, 0.05)
    rows = np.arange(h, dtype=np.float32)[:, None]
    for b in spec["burn"]:
        m = _ell((h, w), b["c"], b["axes"], b["angle"], b["sigma"])
        if "y_max" in b: m *= np.clip((b["y_max"] - rows) / 30, 0, 1)
        gain *= 1 - b["amount"] * m
    for d in spec.get("dodge", []):
        gain *= 1 + d["amount"] * _ell((h, w), d["c"], d["axes"], d["angle"], d["sigma"])
    return np.clip(y * gain[..., None], 0, 1)


if len(sys.argv) > 3:
    SPEC = json.load(open(sys.argv[3])); _relight = cover.relight
    cover.relight = lambda x, mask, face_rows: sculpt(_relight(x, mask, face_rows), SPEC)
sys.argv = ["cover.py", sys.argv[1], sys.argv[2], "--white", "Stop explaining.", "--red", "Start showing."]
cover.main()
