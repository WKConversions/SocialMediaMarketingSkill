import json, wave, numpy as np, sys
E="/home/user/SocialMediaMarketingSkill/lab/edit-15"
W=json.load(open(f"{E}/src/words.json"))
for c in ["7510","7511","7512","7513","7514"]:
    w=wave.open(f"{E}/build/aud/{c}.wav"); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(float)/32768
    hop=480; n=len(x)//hop; r=np.sqrt((x[:n*hop].reshape(n,hop)**2).mean(1)); db=20*np.log10(r+1e-9)
    floor=np.percentile(db,8); thr=floor+12
    act=db>thr
    # speech segments
    segs=[];i=0
    while i<n:
        if act[i]:
            j=i
            while j<n and act[j]: j+=1
            segs.append((i/100,j/100)); i=j
        else: i+=1
    # merge gaps < 0.12
    m=[]
    for s in segs:
        if m and s[0]-m[-1][1]<0.12: m[-1]=(m[-1][0],s[1])
        else: m.append(s)
    m=[s for s in m if s[1]-s[0]>0.05]
    print(c, f"dur {len(x)/48000:.2f} floor {floor:.1f}dB", " ".join(f"{a:.2f}-{b:.2f}" for a,b in m))
    ws=W[c]
    print("   words:", " ".join(f"{a:.2f}:{t}" for a,b,t in ws))
