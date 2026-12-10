"""Offline test: does the policy's grasp target follow the camera images or the robot state?
For approach frames of recorded oracle demos, feed images from episode j with state from episode i (and the reverse),
and regress the predicted grasp position on the object position of the episode that supplied each input."""
import sys, json, glob, os, numpy as np, torch, pandas as pd, pinocchio as pin
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from kinematics import build_rby
import rby1_format as R
CK=sys.argv[1]; TASKS=sys.argv[2].split(','); OUT=sys.argv[3]
OBJ={'T1':'bowl','T3':'ketchup','T8':'middle_bowl','T9':'bowl','T10':'alphabet_soup'}
pol=SmolVLAPolicy.from_pretrained(CK).to('cuda').eval()
pre,post=make_pre_post_processors(pol.config,pretrained_path=CK,preprocessor_overrides={"device_processor":{"device":"cuda"}})
m=build_rby(); dt=m.model.createData(); res={}
for T in TASKS:
    root=os.path.expanduser(f'~/datasets/vla_lab/{T}/oracle'); ds=LeRobotDataset(f'local/{T}',root=root)
    meta=json.load(open(root+'/meta/keyboard_episodes.json'))
    names=json.load(open(meta[0]['raw_directory']+'/initial_state.json'))['joint_names']; arms,_=R._idx(names)
    ep=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root+'/meta/episodes/*/*.parquet'))]).sort_values('episode_index').reset_index(drop=True)
    items=[];objs=[]
    for e in range(20):
        a,b=int(ep.dataset_from_index[e]),int(ep.dataset_to_index[e])
        g=np.array([float(ds[k]['action'][15]) for k in range(a,b)]); close=int(np.where(g<.5)[0][0]); k=a+close-20
        it=ds[k]; items.append(it); lay=meta[e]['initial_layout']['objects_robot_frame'][OBJ[T]]; objs.append([lay['x'],lay['y']])
    objs=np.array(objs)
    def tcp_of(img_from,state_from):
        b={'task':[items[0]['task']],'observation.state':items[state_from]['observation.state'][None]}
        for c in('front','left','right'): b[f'observation.images.{c}']=items[img_from][f'observation.images.{c}'][None]
        torch.manual_seed(0)
        with torch.inference_mode(): ch=post(pol.predict_action_chunk(pre(b)))[0].float().cpu().numpy()
        q=np.zeros(len(names)); q[arms]=ch[20,:14]
        pin.framesForwardKinematics(m.model,dt,m.q_from_dict(dict(zip(names,q)))); return dt.oMf[m.frame['left']].translation[:2].copy()
    perm=np.roll(np.arange(20),7); P_same=[];P_img=[];P_st=[]
    for i in range(20):
        j=perm[i]; P_same.append(tcp_of(i,i)); P_img.append(tcp_of(j,i)); P_st.append(tcp_of(i,j))
    P_same,P_img,P_st=map(np.array,(P_same,P_img,P_st))
    sl=lambda X,Y:[float(np.polyfit(X[:,c],Y[:,c],1)[0]) for c in range(2)]
    res[T]={'same_vs_obj':sl(objs,P_same),'imgswap_vs_img_obj':sl(objs[perm],P_img),'imgswap_vs_state_obj':sl(objs,P_img),
            'stateswap_vs_state_obj':sl(objs[perm],P_st),'stateswap_vs_img_obj':sl(objs,P_st)}
    print(T,{k:[round(x,2) for x in v] for k,v in res[T].items()},flush=True)
json.dump(res,open(OUT,'w'),indent=1)
