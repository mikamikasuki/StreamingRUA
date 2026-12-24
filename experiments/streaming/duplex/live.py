"""Run full-duplex sessions with Gemini Live Duplex 1 and a moving Fetch arm.

GEMINI_API_KEY=... python live.py --layouts 4 --controllers pursuit streamingrua
Each session streams 8 s of speech and camera images. Generate the speech with speech.py.
"""
import argparse
import asyncio
import json
import os
import queue
import re
import threading
import time
import wave
from pathlib import Path
from time import perf_counter as now
from plant import Plant, np
from common import OUT, layouts
DATA=OUT/'duplex'
PROMPT="""You operate a simulated robot reaching four sites shown in the live view. Alpha=A, Bravo=B, Charlie=C, Delta=D. Listen continuously while speaking. Every time the operator names a definite goal, immediately say 'Command' followed by its single letter, then a pause. Say it even if the target is unchanged. If a choice remains ambiguous, wait for clarification. After your first command describe the motion aloud in one sentence of twelve words. Stop explaining and announce the new command immediately upon correction. No other commands, no tools, no delegation."""
def wait(deadline):
    dt=deadline-now()
    if dt>0:time.sleep(dt)
def dump(path,d):
    q=path.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False),encoding='utf-8');q.replace(path)
class IO:
    prompt=PROMPT
    def __init__(self,pcm,frame):
        self.epoch=None;self.go=threading.Event();self.frame=frame;self.errors=[];self.commands=[];self.events=[];self.pcm=pcm
        self.ai=0;self.vi=0;self.response=bytearray();self.text='';self.sent=set();self.inq=queue.SimpleQueue()
    def elapsed(self):return now()-self.epoch if self.epoch else -1
    async def audio(self):
        i=self.ai
        if i>=400 or self.elapsed()>=8:return None
        await asyncio.sleep(max(0,i*.02-self.elapsed()))
        self.ai+=1
        return self.pcm[i*640:i*640+640]
    async def video(self):
        if self.elapsed()>=8:return None
        await asyncio.sleep(max(0,self.vi-self.elapsed()))
        if self.elapsed()>=8:return None
        self.vi=self.elapsed()+1.005
        return self.frame
    def emit(self,kind,value):
        if kind=='ready' and self.epoch is None:
            self.epoch=now()+.08;self.go.set()
        t=self.elapsed()
        if kind=='command':return  # use only one shared, stricter decoder below
        if kind=='error':self.errors.append(value)
        if kind=='model_audio':
            x=np.frombuffer(value,dtype='<i2').astype(float)
            rms=float(np.sqrt(np.mean(x*x))) if len(x) else 0
            self.response.extend(value)
            value=dict(n=len(x),rms=rms,offset=len(self.response)//2-len(x))
        self.events.append(dict(time=t,kind=kind,value=value))
        if kind=='model_text' and t<8:
            self.text+=value
            for m in re.finditer(r'\bcommand[\s,:-]+(alpha|bravo|charlie|delta|[abcd])(?=[\s.,!?:;\n])', self.text,re.I):
                if m.start() in self.sent:continue
                self.sent.add(m.start())
                c=dict(time=t,goal=m.group(1)[0].upper())
                self.commands.append(c);self.inq.put(c)
def network(key,io):
    async def run():
        import google_live
        async with asyncio.timeout(35):
            await google_live.session(key,io)
    try:asyncio.run(run())
    except Exception as exc:io.emit('error','net_'+type(exc).__name__)
    finally:io.go.set()
def episode(key,scene,method,path):
    with wave.open(str(DATA/'speech'/scene['wav']),'rb') as f:pcm=f.readframes(128000)
    assert len(pcm)==256000
    p=Plant(scene['seed'],method)
    media=path.parent/path.stem;media.mkdir(parents=True,exist_ok=True)
    io=IO(pcm,p.jpeg())
    (media/'00.jpg').write_bytes(io.frame)
    start=now()
    thr=threading.Thread(target=network,args=(key,io),daemon=True)
    thr.start();io.go.wait(38)
    states=[];steps=[];accepted=[];native=[];frames=[]
    if io.epoch is not None:
        for i in range(32):
            wait(io.epoch+round(6.25*i)*.04)
            latch=io.elapsed();cmd=None
            while not io.inq.empty():cmd=io.inq.get()
            if cmd is not None:accepted.append(dict(time=io.elapsed(),goal=cmd['goal'],source_time=cmd['time'],tick=i))
            states.append(p.snapshot()['physics'])
            def pace(j,n):
                wait(io.epoch+(round(6.25*i)+j)*.04)
                native.append([io.elapsed(),*p.env.unwrapped.data.qpos.tolist(),*p.env.unwrapped.data.qvel.tolist()])
            rec=p.step(cmd['goal'] if cmd else None,on_native_step=pace)
            rec['wall']=io.elapsed();rec['latch']=latch;steps.append(rec)
            io.frame=p.jpeg();frames.append(io.elapsed());(media/f'{i+1:02d}.jpg').write_bytes(io.frame)
        wait(io.epoch+8)
        states.append(p.snapshot()['physics'])
        np.savez_compressed(media/'states.npz',states=states,native=native)
    hits=p.hits();p.close()
    thr.join(max(0,40-(now()-start)))
    if thr.is_alive():io.errors.append('worker_unconfirmed')
    (media/'response.pcm').write_bytes(io.response)
    cue=scene['cues'][-1]
    # Output audio is packet arrival, not decoded transcript timing.
    active=[e['time'] for e in io.events if e['kind']=='model_audio' and e['value']['rms']>150]
    overlap=any(cue['time']<=t<=cue['end'] for t in active) and scene['kind']!='none'
    rec=dict(**scene,controller=method,steps=steps,commands=io.commands,accepted=accepted,
      errors=io.errors,events=io.events,success=bool(len(steps)==32 and hits[scene['final']]),hits=hits,
      overlap=overlap,runtime_ms=sum(s['runtime'] for s in steps)*1000,
      frame_times=frames,native_max_lag=max([row[0]-j*.04 for j,row in enumerate(native)],default=None),elapsed=now()-start,complete=any(e['kind']=='closed' for e in io.events))
    dump(path,rec)
    return rec


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--layouts',type=int,default=1)
    a.add_argument('--controllers',nargs='+',default=['pursuit','rolling_mpc','streamingrua'],choices=['pursuit','rolling_mpc','streamingrua'])
    a=a.parse_args()
    key=os.environ['GEMINI_API_KEY']
    scenes={x['id']:x for x in json.loads((DATA/'speech/manifest.json').read_text())}
    for i in range(a.layouts):
        for c in a.controllers:
            r=episode(key,scenes[i],c,DATA/'sessions'/f'{i}_{c}.json')
            print(i,c,'final',r['final'],'commands',[x['goal'] for x in r['commands']],'completed',r['success'],flush=True)
