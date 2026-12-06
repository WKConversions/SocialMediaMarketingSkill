"""Word timings for the four clips (faster-whisper medium.en) -> src/words.json.   venv-asr/bin/python -I build/asr.py"""
import json, subprocess
import numpy as np
from faster_whisper import WhisperModel
E = "/home/user/SocialMediaMarketingSkill/lab/edit-17"
m = WhisperModel("medium.en", device="cpu", compute_type="int8")
out = {}
for c in ["7636", "7637", "7639", "7640"]:
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f"{E}/src/IMG_{c}.mov", "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     capture_output=True, check=True).stdout, np.float32)
    segs, _ = m.transcribe(a, language="en", word_timestamps=True, beam_size=5,
                           initial_prompt="Google searches, sales funnel, Airbnb, SEO, location-specific landing pages, search intent, CAC, ROI.")
    ws = [[round(w.start, 2), round(w.end, 2), w.word.strip()] for s in segs for w in s.words]
    out[c] = ws
    print(c, " ".join(f"{a:.2f}:{t}" for a, b, t in ws), flush=True)
json.dump(out, open(f"{E}/src/words.json", "w"), indent=1)
