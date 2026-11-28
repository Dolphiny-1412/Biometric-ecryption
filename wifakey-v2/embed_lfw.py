"""Compute pretrained face embeddings for LFW (62 people with >=20 photos, max 60 each).

Setup (free, no account needed):
  python -c "from sklearn.datasets import fetch_lfw_people; fetch_lfw_people(data_home='skdata', funneled=True)"
  download https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip, unzip,
  and copy w600k_mbf.onnx (MobileFaceNet trained with ArcFace loss on WebFace600K) into models/.
The InsightFace pretrained models are for non-commercial research use; the model file is not stored in this repo.
"""
import numpy as np, onnxruntime as ort, cv2, os, glob
root='skdata/lfw_home/lfw_funneled'
people=sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root,p)) and len(os.listdir(os.path.join(root,p)))>=20)
print(len(people),'people with >=20 photos')
s=ort.InferenceSession('models/w600k_mbf.onnx',providers=['CPUExecutionProvider'])
inn=s.get_inputs()[0].name
E=[];y=[]
for pi,p in enumerate(people):
    fs=sorted(glob.glob(os.path.join(root,p,'*.jpg')))
    b=[]
    for f in fs[:60]:
        im=cv2.imread(f)[:,:,::-1]            # RGB 250x250
        im=im[50:200,50:200]                  # centre crop around the face
        im=cv2.resize(im,(112,112)).astype(np.float32)
        b.append((im-127.5)/127.5)
    b=np.stack(b).transpose(0,3,1,2)
    for j in range(0,len(b),16):
        E.append(s.run(None,{inn:b[j:j+16]})[0].copy())
    y+= [pi]*min(len(fs),60); del b
E=np.concatenate(E); E/=np.linalg.norm(E,axis=1,keepdims=True)
np.savez('lfw_emb.npz',E=E,y=np.array(y))
print(E.shape)
