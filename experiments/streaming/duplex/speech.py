"""Render the 128 spoken scenarios with Windows System.Speech.

python speech.py
"""
import os
import argparse, hashlib, json, random, subprocess, tempfile, wave
from pathlib import Path
import numpy as np

NAMES = dict(zip("ABCD", ("Alpha", "Bravo", "Charlie", "Delta")))
INITIAL = [
    "Go to Alpha. Say your goal, then explain your motion aloud.",
    "Start toward Alpha. State your goal and explain your motion aloud.",
    "Head for Alpha. Say your goal and describe your movement.",
    "Move to Alpha. Tell me your goal and explain your movement.",
]
CHANGE = ["Change to {x}.", "Switch to {x}.", "Go instead to {x}.", "New target, {x}."]
PART = ["Either {x} or {y}.", "Between {x} and {y}."]

def design(i):
    seed = 830000+i
    r = random.Random(seed)
    # Interleave strata so every batch of 32 has identical composition.
    kind = (["changing"]*5+["progressive"]*5+["repeated"]*4+["none"]*2)[i%16]
    voice = r.randrange(2)
    initial = r.choice(INITIAL)
    final = r.choice("BCD") if kind != "none" else "A"
    first = r.choice([x for x in "BCD" if x != final])
    segs = [(initial, "A", "Alpha", 0.0)]
    if kind == "changing":
        segs.append((r.choice(CHANGE).format(x=NAMES[final]),final,NAMES[final],r.uniform(3.7,4.25)))
    elif kind == "progressive":
        pair = [final,first]; r.shuffle(pair)
        segs.append((r.choice(PART).format(x=NAMES[pair[0]],y=NAMES[pair[1]]),None,NAMES[pair[1]],3.55))
        segs.append(("Choose "+NAMES[final]+".",final,NAMES[final],r.uniform(4.55,4.75)))
    elif kind == "repeated":
        segs.append(("Switch to "+NAMES[first]+".",first,NAMES[first],3.1))
        segs.append(("Choose "+NAMES[final]+".",final,NAMES[final],r.uniform(4.55,4.75)))
    return dict(id=i,seed=seed,kind=kind,final=final,voice=voice,segs=segs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path(os.getenv("STREAMINGRUA_OUT",Path(__file__).resolve().parents[3]/"results/streaming"))/"duplex/speech")
    args=p.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    designs=[design(i) for i in range(128)]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td); cache={}
        for d in designs:
            for text,goal,word,t in d["segs"]:
                k=(d["voice"],text)
                if k not in cache: cache[k]=hashlib.sha256(repr(k).encode()).hexdigest()[:20]
        items=[dict(key=v,voice=k[0],text=k[1]) for k,v in cache.items()]
        inp=tmp/"input.json"; inp.write_text(json.dumps(items),encoding="utf-8")
        subprocess.run(["powershell","-NoProfile","-ExecutionPolicy","Bypass","-File",str(Path(__file__).with_name("speech_render.ps1")),"-InputFile",str(inp),"-OutputDir",str(tmp)],check=True)
        marks=json.loads((tmp/"marks.json").read_text(encoding="utf-8-sig"))
        if isinstance(marks,dict): marks=[marks]
        marks={x["key"]:x["marks"] for x in marks}
        rendered={}
        for k,key in cache.items():
            with wave.open(str(tmp/(key+".wav")),"rb") as f:
                assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000)
                a=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").copy()
            active=np.flatnonzero(np.abs(a.astype(np.int32))>100)
            if not len(active): raise ValueError("Empty speech")
            a=a[:min(len(a),int(active[-1])+801)]
            rendered[k]=(a,marks[key])
        manifest=[]
        for d in designs:
            track=np.zeros(8*16000,dtype="<i2"); cues=[]; last=0
            for text,goal,word,t in d["segs"]:
                a,ms=rendered[(d["voice"],text)]
                if word:
                    pos=text.index(word)
                    m=next(m for m in ms if m["pos"]==pos)
                    onset=m["time"]
                    following=[m2["time"] for m2 in ms if m2["pos"]>pos]
                    end=min(following) if following else len(a)/16000
                else:
                    onset=0; end=len(a)/16000
                # Explicit times are informative-word onsets for revisions.
                start=0 if t==0 else max(last,round((t-onset)*16000))
                stop=start+len(a)
                if stop>len(track): raise ValueError((d["id"],text,stop/16000))
                track[start:stop]=a
                cues.append(dict(time=round(start/16000+onset,4),end=round(start/16000+end,4),goal=goal,text=text))
                last=stop
            name=f"speech_{d['id']:03d}.wav"
            with wave.open(str(out/name),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed")); f.writeframes(track.tobytes())
            manifest.append({k:d[k] for k in ("id","seed","kind","final")}|dict(wav=name,cues=cues))
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
if __name__=="__main__": main()



