import wave, numpy as np
w = wave.open("/home/user/SocialMediaMarketingSkill/lab/edit-17/music/track.wav"); sr = w.getframerate()
x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32).reshape(-1, 2).mean(1) / 32768
hop = 240                                              # 5 ms
n = len(x) // hop; fr = x[:n * hop].reshape(n, hop)
rms = np.sqrt((fr ** 2).mean(1)); db = 20 * np.log10(rms + 1e-9)
peak = np.abs(fr).max(1)
# onset strength: rise of short-term energy (log), 5 ms grid
on = np.maximum(0, np.diff(db, prepend=db[0]))
first = np.argmax(db > db.max() - 50) * hop / sr
print(f"first audible ~{first:.3f}s, sr {sr}, dur {len(x)/sr:.2f}s")
for a, b in ((0, 20),):
    i0, i1 = int(a * sr / hop), int(b * sr / hop)
    # loudness per 0.25 s
    print(" ".join(f"{a + k*0.25:5.2f}:{db[i0 + k*50:i0 + (k+1)*50].mean():5.1f}" for k in range(int((b - a) * 4))))
i0, i1 = int(10.5 * sr / hop), int(12.5 * sr / hop)
seg = on[i0:i1]; idx = np.argsort(seg)[::-1][:8]
for k in sorted(idx): print(f"  onset at {(i0 + k) * hop / sr:7.3f}s  rise {seg[k]:5.1f} dB  level {db[i0 + k]:6.1f} dB  peak {20*np.log10(peak[i0+k]+1e-9):6.1f}")
