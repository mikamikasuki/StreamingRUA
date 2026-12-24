"""Animate one full-duplex layout with both commands delivered at the end of their deciding word.

python demo.py [LAYOUT] [OUTPUT.gif]     needs ffmpeg
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from plant import DATA,Plant,np
import mujoco

LAYOUT=int(sys.argv[1]) if len(sys.argv)>1 else 4
TARGET=Path(sys.argv[2]) if len(sys.argv)>2 else Path('streamingrua_demo.gif')
SESSION=next(r for r in json.loads((DATA/'duplex_sessions.json').read_text()) if r['layout']==LAYOUT)
FINAL=SESSION['final']


def simulate():
    import csv
    out={'cues':SESSION['cues']}
    for r in csv.DictReader(open(DATA/'duplex_replays.csv')):
        if int(r['layout'])!=LAYOUT or r['schedule']!='word_end' or r['controller']=='rolling_mpc':continue
        S={int(a):b for a,b in (c.split(':') for c in r['commands'].split())};out['S']=S
        p=Plant(830000+LAYOUT,r['controller']);d=p.env.unwrapped.data;q=[];re=[p.reachability()]
        def cap(*_):q.append((d.qpos.copy(),d.mocap_pos.copy(),d.mocap_quat.copy(),d.site('robot0:grip').xpos.copy()))
        while p.tick<32:
            p.step(S.get(p.tick),on_native_step=cap);re.append(p.reachability())
        cap();out[r['controller']]=dict(q=q,re=re,goals=p.goals,d={k:float(np.linalg.norm(p.state[:3]-g)) for k,g in zip('ABCD',p.goals)})
    return out,p.env.unwrapped


D,u=simulate();m,d=u.model,u.data
W,H=1000,560;PW,PH=488,366
def font(size,bold=False):
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:return ImageFont.truetype(name,size)
    except OSError:return ImageFont.load_default(size)
INK,MUT,LOST,OK,BAD,BLUE=(22,27,34),(101,109,118),(208,215,222),(26,127,55),(207,34,46),(9,105,218)
NAME=dict(A='Alpha',B='Bravo',C='Charlie',D='Delta')
m.geom('floor0').rgba=[.93,.94,.96,1];m.geom_matid[0]=-1;m.mat('table_mat').rgba=[.80,.83,.88,1]
m.vis.headlight.ambient[:]=.38;m.vis.headlight.diffuse[:]=.5;m.vis.headlight.specular[:]=.1
for i in range(m.ngeom):
    if m.body(m.geom_bodyid[i]).name=='robot0:mocap':m.geom_rgba[i,3]=0
for i in range(m.nsite):m.site_rgba[i]=0
m.tex_data[m.tex_adr[0]:m.tex_adr[0]+m.tex_height[0]*m.tex_width[0]*m.tex_nchannel[0]]=246
m.vis.global_.offwidth=PW*2;m.vis.global_.offheight=PH*2
R=mujoco.Renderer(m,PH*2,PW*2);cam=mujoco.MjvCamera();cam.lookat[:]=[1.22,.76,.50];cam.distance=1.42;cam.azimuth=128;cam.elevation=-34
def proj(p):
    c=R.scene.camera[0];g=R.scene.camera[1];pos=(np.array(c.pos)+np.array(g.pos))/2;f,up=np.array(c.forward),np.array(c.up);r=np.cross(f,up);v=np.array(p)-pos
    z=v@f;h=c.frustum_top/c.frustum_near;return PW/2+(v@r)/z/h*PH/2,PH/2-(v@up)/z/h*PH/2
def scene(q,re,goal,goals,tr):
    d.qpos[:]=q[0];d.mocap_pos[:]=q[1];d.mocap_quat[:]=q[2];mujoco.mj_forward(m,d);R.update_scene(d,cam)
    def add(t,size,pos,rgba):
        g=R.scene.geoms[R.scene.ngeom];mujoco.mjv_initGeom(g,t,np.array(size,float),np.array(pos,float),np.eye(3).ravel(),np.array(rgba,np.float32));R.scene.ngeom+=1
    for k,g in zip('ABCD',goals):
        alive=re[k]['predicted'];c=[.04,.41,.85,.78] if k==goal else [.10,.50,.22,.55] if alive else [.55,.58,.62,.35]
        if not alive and k==goal:c=[.81,.13,.18,.78]
        add(mujoco.mjtGeom.mjGEOM_SPHERE,[.032]*3,g,c)
    for x in tr[::3]:add(mujoco.mjtGeom.mjGEOM_SPHERE,[.0055]*3,x,[1,.55,.1,.9])
    return Image.fromarray(R.render()).resize((PW,PH),Image.LANCZOS)
def frame(i,end=False):
    t=min(i*.04,8.);tick=max(k for k in range(33) if round(6.25*k)<=i);C=D['cues'];im=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(im)
    goal=None
    for k,v in D['S'].items():
        if tick>=k:goal=v
    say=None
    for c in C:
        if t>=c['time']:say=c['text'].split('.')[0]+'.'
    dr.text((16,15),'Operator',font=font(17),fill=MUT)
    if say:
        w=dr.textlength('“'+say+'”',font=font(22,True));dr.rounded_rectangle((108,8,108+w+28,44),18,fill=(221,244,255));dr.text((122,12),'“'+say+'”',font=font(22,True),fill=BLUE)
    dr.text((W-118,14),f'{t:.1f} / 8 s',font=font(20,True),fill=INK)
    for n,(key,tt) in enumerate([('pursuit','Follows the latest command'),('streamingrua','StreamingRUA')]):
        s=D[key];x0=8+n*(PW+8);re=s['re'][tick];goals=s['goals'];tr=[a[3] for a in s['q'][:i+1]]
        dr.text((x0+6,56),tt,font=font(20,True),fill=INK)
        im.paste(scene(s['q'][min(i,200)],re,goal,goals,tr),(x0,86))
        for k,g in zip('ABCD',goals):
            px,py=proj(g);px+=x0;py+=86+(30 if k=='A' else -30);col=INK if re[k]['predicted'] else (140,149,159)
            if k==goal:col=BLUE if re[k]['predicted'] else BAD
            f=font(17,True);w=dr.textlength(NAME[k],font=f);dr.rounded_rectangle((px-w/2-6,py-12,px+w/2+6,py+12),6,fill='white');dr.text((px-w/2,py-10),NAME[k],font=f,fill=col)
        y=462;dr.text((x0+6,y+5),'Still reachable',font=font(16),fill=MUT);x=x0+140
        for k in 'ABCD':
            al=re[k]['predicted'];f=font(16,True);w=dr.textlength(NAME[k],font=f)+20
            dr.rounded_rectangle((x,y,x+w,y+30),8,fill=(218,251,225) if al else (246,248,250),outline=(74,194,107) if al else LOST)
            dr.text((x+10,y+5),NAME[k],font=f,fill=OK if al else (175,184,193))
            if not al:dr.line((x+7,y+15,x+w-7,y+15),fill=(175,184,193),width=2)
            x+=w+7
        if end:
            ok=s['d'][FINAL]<=.05;txt='Reached '+NAME[FINAL] if ok else f"Missed {NAME[FINAL]} by {100*s['d'][FINAL]:.0f} cm"
            dr.text((x0+6,506),('✓ ' if ok else '✗ ')+txt,font=font(24,True),fill=OK if ok else BAD)
        elif goal==FINAL:dr.text((x0+6,508),'Moving to '+NAME[FINAL] if re[FINAL]['predicted'] else 'Moving to '+NAME[FINAL]+', already out of reach',font=font(20),fill=MUT)
        elif goal=='A':dr.text((x0+6,508),'Heading for Alpha' if n==0 else 'Keeping every request within reach',font=font(20),fill=MUT)
    dr.line((8,552,W-8,552),fill=LOST,width=3);dr.line((8,552,8+(W-16)*t/8,552),fill=BLUE,width=3)
    return im
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        k=0
        for i in range(0,201,2):
            frame(i,i>=200).save(f'{tmp}/{k:04d}.png');k+=1
        for _ in range(30):
            frame(200,True).save(f'{tmp}/{k:04d}.png');k+=1
        subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','12.5','-i',f'{tmp}/%04d.png','-vf',
            'split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',str(TARGET)],check=True)
