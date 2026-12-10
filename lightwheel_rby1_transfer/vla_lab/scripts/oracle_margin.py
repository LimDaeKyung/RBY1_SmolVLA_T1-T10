"""Oracle margins per task, from raw records kept after export (no images, no GPU).
  run_python.sh oracle_margin.py T1 T2 ...   -> prints table, writes oracle_margin.json
"""
import sys, json, glob, os
import numpy as np, pinocchio as pin
from kinematics import build_rby
D=os.path.expanduser('~/datasets/vla_lab')
JOINT={'T4':('StorageFurniture136_Drawer001_joint',0.1148,'ge'),'T5':('microjoint',0.942,'ge'),
       'T6':('knob_center_joint',0.35,'ge'),'T7':('StorageFurniture136_Drawer001_joint',0.0689,'ge'),
       'T9':('StorageFurniture136_Drawer003_joint',0.00115,'le')}
GOAL={'T1':('bowl','plate',.065),'T2':('bowl','plate',.08),'T3':('ketchup','basket',.10),'T8':('middle_bowl','back_bowl',.14)}
GRASP={'T1':'bowl','T2':'bowl','T3':'ketchup','T7':'bowl','T8':'middle_bowl','T9':'bowl','T10':'alphabet_soup'}
model=build_rby(); data=model.model.createData()
def tcp_path(side,state,names):
    out=[]
    for q in state:
        pin.framesForwardKinematics(model.model,data,model.q_from_dict(dict(zip(names,q))))
        out.append(data.oMf[model.frame[side]].translation.copy())
    return np.array(out)
def st(v): v=np.asarray(v,float); return dict(n=len(v),mean=float(v.mean()),sd=float(v.std()),min=float(v.min()),max=float(v.max()))
res={}
for T in sys.argv[1:]:
    raw=f'{D}/{T}/oracle_raw'; rows=[json.loads(l) for l in open(raw+'/oracle_attempts.jsonl')]
    rows=[r for r in rows if r['saved']]; r_={}
    if T in JOINT:
        j,th,m=JOINT[T]; v=[next(abs(x) for g in r['final_state']['joints'].values() for n,x in g.items() if n==j) for r in rows]
        r_['final_joint']=st(v); r_['joint_margin']=st([(x-th) if m=='ge' else (th-x) for x in v])
    if T in GOAL:
        o,g,rad=GOAL[T]; v=[np.linalg.norm(np.array(r['final_state']['objects'][o][:2])-np.array(r['final_state']['objects'][g][:2])) for r in rows]
        r_['place_margin_m']=st(rad-np.array(v))
    off=[];align=[];tot=[];pathy=[]
    for r in rows:
        ep=f"{raw}/{r['raw']}"; z=np.load(ep+'/trajectory.npz'); meta=json.load(open(ep+'/initial_state.json')); names=meta['joint_names']
        s,a=z['observation.state'],z['action']
        # first close command of a gripper (target finger leaves the open position)
        c={}
        for side,p in (('left','l'),('right','r')):
            k=names.index(f'gripper_finger_{p}2'); w=np.where(a[:,k]<0.045-1e-4)[0]
            if len(w): c[side]=int(w[0])
        side=min(c,key=c.get); t=c[side]; P=tcp_path(side,s,names); tot.append(len(s))
        # alignment frames: last contiguous frames before close with TCP within 10 cm of the close position
        d=np.linalg.norm(P[:t+1]-P[t],axis=1); k=t
        while k>0 and d[k-1]<=0.10: k-=1
        align.append(t-k)
        o=GRASP.get(T); lay=meta['layout']['objects_robot_frame'].get(o) if o else None
        if lay and 'x' in lay: off.append([P[t,0]-lay['x'],P[t,1]-lay['y'],P[t,2]])
    r_['frames']=st(tot); r_['align_frames']=st(align); r_['align_share']=float(np.sum(align)/np.sum(tot))
    if off: o=np.array(off); r_['grasp_offset_xyz_mean']=o.mean(0).round(4).tolist(); r_['grasp_offset_xyz_sd']=o.std(0).round(4).tolist()
    res[T]=r_
f=os.path.expanduser('~/vla_lab_runs/analysis/oracle_margin.json')
old=json.load(open(f)) if os.path.exists(f) else {}; old.update(res); json.dump(old,open(f,'w'),indent=1)
for T,r in res.items():
    print(T,'frames %.0f'%r['frames']['mean'],'align %.1f (%.1f%%)'%(r['align_frames']['mean'],100*r['align_share']))
    for k in('joint_margin','final_joint','place_margin_m'):
        if k in r: print('   ',k,{a:round(b,4) for a,b in r[k].items()})
    if 'grasp_offset_xyz_mean' in r: print('    grasp offset',r['grasp_offset_xyz_mean'],'sd',r['grasp_offset_xyz_sd'])
