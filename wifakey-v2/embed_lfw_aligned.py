"""Aligned embeddings for LFW with two free pretrained InsightFace models (buffalo_l: SCRFD detector + ResNet-50 ArcFace;
w600k_mbf: MobileFaceNet). Faces are detected, 5-point aligned to 112x112, then embedded. Writes emb_cache/*.npz, then
combine them (see lfw_emb_aligned.npz). Needs: pip install insightface onnxruntime; LFW via sklearn fetch_lfw_people(data_home='skdata', funneled=True);
models from the public InsightFace v0.7 releases (buffalo_l.zip, buffalo_sc.zip). Non-commercial research models, not stored in this repo.
Resumable: run repeatedly, it skips finished people."""
import numpy as np, onnxruntime as ort, cv2, os, glob, sys, time
from insightface.app import FaceAnalysis
from insightface.utils import face_align
root='skdata/lfw_home/lfw_funneled'
people=sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root,p)) and len(os.listdir(os.path.join(root,p)))>=20)
app=FaceAnalysis(name='buffalo_l',allowed_modules=['detection'],providers=['CPUExecutionProvider']); app.prepare(ctx_id=-1,det_size=(320,320))
def rec(path): 
    s=ort.InferenceSession(path,providers=['CPUExecutionProvider']); return s,s.get_inputs()[0].name
r50,n50=rec('models/buffalo_l/w600k_r50.onnx')
mbf,nmb=rec('models/w600k_mbf.onnx')
def emb(s,n,imgs):
    b=((np.stack(imgs).astype(np.float32)-127.5)/127.5).transpose(0,3,1,2)
    return np.concatenate([s.run(None,{n:b[j:j+8]})[0].copy() for j in range(0,len(b),8)])
t0=time.time()
for pi,p in enumerate(people):
    out=f'emb_cache/{pi}.npz'
    if os.path.exists(out): continue
    if time.time()-t0>95: print('time up at',pi); break
    fs=sorted(glob.glob(os.path.join(root,p,'*.jpg')))[:40]
    al=[];crop=[];det=[]
    for f in fs:
        im=cv2.imread(f)
        faces=app.get(im)
        c=cv2.resize(im[50:200,50:200],(112,112))[:,:,::-1]
        crop.append(c)
        if faces:
            fc=max(faces,key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            al.append(face_align.norm_crop(im,fc.kps,112)[:,:,::-1]); det.append(1)
        else:
            al.append(c); det.append(0)
    np.savez(out,r50_al=emb(r50,n50,al),mbf_al=emb(mbf,nmb,al),det=np.array(det),y=np.full(len(fs),pi))
    print(pi,p,len(fs),'det',sum(det))
else: print('ALL DONE')
