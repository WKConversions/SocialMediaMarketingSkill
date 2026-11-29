"""Cover for edit-15 with the skill's cover.py (client cover style); rembg is not installed here, so the subject
mask comes from BiRefNet-lite (lab/edit-14/build/seg.py), choked and softened the same way cover.py does it.
    venv-qc/bin/python -I build/cover_run.py FRAME.png OUT_DIR"""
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
sys.argv = ["cover.py", sys.argv[1], sys.argv[2], "--white", "Stop explaining.", "--red", "Start showing."]
cover.main()
