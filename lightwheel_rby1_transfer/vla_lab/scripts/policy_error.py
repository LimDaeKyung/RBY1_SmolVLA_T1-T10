"""Policy-error and reaction diagnosis from eval_smolvla.py npz files (no simulator).
  python policy_error.py EVAL_DIR
Per episode: aim error = (TCP-object) at each close event minus the oracle mean offset (oracle_margin.json);
empty carry = gripper closed, object not lifted 3 cm, TCP travels > 10 cm before reopening;
attempts = close events; recovered = object lifted after a first close that did not lift it;
idle_tail = last run of steps with arm target change < 0.001 rad.
"""
import sys, json, glob, os
import numpy as np
ROOT=os.path.expanduser(sys.argv[1]); OM=json.load(open(os.path.expanduser('~/vla_lab_runs/analysis/oracle_margin.json')))
OBJ={'T1':'bowl','T2':'bowl','T3':'ketchup','T7':'bowl','T8':'middle_bowl','T9':'bowl','T10':'alphabet_soup'}
out={}
for d in sorted(glob.glob(ROOT+'/T*'),key=lambda p:int(os.path.basename(p)[1:])):
    T=os.path.basename(d)
    if T not in OBJ: continue
    rec=[]
    for f in sorted(glob.glob(d+'/episode_seed*.npz')):
        z=np.load(f); tr=[json.loads(x) for x in z['trace']]; act=z['actions']; o=OBJ[T]
        if not tr or o not in tr[0]: continue
        P={s:np.array([r['tcp_'+s] for r in tr]) for s in('left','right')}; C={s:act[:len(tr),15 if s=='left' else 14]<=.5 for s in P}
        Q=np.array([r[o][:3] for r in tr]); z0=Q[0,2]; lift_t=np.where(Q[:,2]-z0>=.03)[0]
        s='left'; c=C[s]; st=[t for t in range(1,len(c)) if c[t] and not c[t-1]]
        # real grasp tries only: TCP within 25 cm of the object when closing (T7 closes on the drawer first)
        ev=[t for t in st if np.linalg.norm(P[s][t,:2]-Q[t,:2])<.25]
        e={'seed':int(os.path.basename(f)[12:-4]),'success':bool(z['success']),'attempts':len(ev)}
        if ev:
            t=ev[0]; e['first_close']=t; e['offset']=(P[s][t]-np.r_[Q[0,:2],0]).tolist(); e['moved_before']=float(np.linalg.norm(Q[t,:2]-Q[0,:2]))
            ref=OM.get(T,{}).get('grasp_offset_xyz_mean')
            if ref: e['aim_err']=(np.array(e['offset'])-np.array(ref)).tolist()
            r=next((k for k in range(t,len(c)) if not c[k]),len(c))
            lifted=bool(len(lift_t) and lift_t[0]<=r); e['first_lifted']=lifted
            e['empty_carry']=bool((not lifted) and np.linalg.norm(P[s][t:r]-P[s][t],axis=1).max()>.10)
            e['recovered']=bool((not lifted) and len(lift_t) and lift_t[0]>r)
        a=np.abs(np.diff(act[:,:14],axis=0)).max(1)<.001; k=len(a)
        while k>0 and a[k-1]: k-=1
        e['idle_tail']=len(a)-k; rec.append(e)
    if not rec: continue
    miss=[e for e in rec if e.get('first_lifted') is False]; A=[e['aim_err'] for e in rec if 'aim_err' in e]
    hit=np.array([e['aim_err'] for e in rec if 'aim_err' in e and e['first_lifted']] or np.empty((0,3))); ms=np.array([e['aim_err'] for e in miss if 'aim_err' in e] or np.empty((0,3)))
    f=lambda x:np.round(np.median(np.abs(x),0)*1000,1).tolist() if len(x) else None
    print(T,'n',len(rec),'succ',sum(e['success'] for e in rec),'| first close lifted',sum(e.get('first_lifted') is True for e in rec),'missed',len(miss),
          '| of missed: empty carry',sum(e['empty_carry'] for e in miss),'recovered',sum(e['recovered'] for e in miss),
          '| median |aim err| mm xyz hit',f(hit),'miss',f(ms),'| idle tail median',float(np.median([e['idle_tail'] for e in rec if not e['success']] or [0])))
    out[T]=rec
json.dump(out,open(ROOT+'/policy_error.json','w'),indent=1)
