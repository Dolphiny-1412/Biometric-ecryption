"""Face detection, alignment and embedding with free pretrained InsightFace ONNX models.

Models (SCRFD detector + ResNet-50 ArcFace, from the public InsightFace v0.7 'buffalo_l' release) are downloaded
on first use and cached. They are for non-commercial research use and are not stored in this repo.
"""
import os, io, zipfile, urllib.request
import numpy as np, cv2, onnxruntime as ort

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
NEEDED = ("det_10g.onnx", "w600k_r50.onnx")
ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def ensure_models(d=None):
    d = d or os.path.join(os.environ.get("TMPDIR", "/tmp"), "buffalo_l")
    os.makedirs(d, exist_ok=True)
    if all(os.path.exists(os.path.join(d, f)) for f in NEEDED):
        return d
    data = urllib.request.urlopen(URL, timeout=300).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for f in NEEDED:
            with open(os.path.join(d, f), "wb") as o:
                o.write(z.read(f))
    return d


def _nms(dets, thr=0.4):
    x1, y1, x2, y2, s = dets.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1); order = s.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        order = order[1:][inter / (areas[i] + areas[order[1:]] - inter) <= thr]
    return keep


class FaceEngine:
    def __init__(self, model_dir=None):
        d = ensure_models(model_dir)
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        self.det = ort.InferenceSession(os.path.join(d, "det_10g.onnx"), so, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(os.path.join(d, "w600k_r50.onnx"), so, providers=["CPUExecutionProvider"])
        self.din = self.det.get_inputs()[0].name; self.rin = self.rec.get_inputs()[0].name

    def detect(self, bgr, size=640, thr=0.5):
        h, w = bgr.shape[:2]; r = size / max(h, w)
        nh, nw = int(h * r), int(w * r)
        canvas = np.zeros((size, size, 3), np.uint8); canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        out = self.det.run(None, {self.din: blob})
        boxes, kpss = [], []
        for idx, stride in enumerate((8, 16, 32)):
            scores = out[idx][:, 0]; bb = out[idx + 3] * stride; kp = out[idx + 6] * stride
            g = size // stride
            ys, xs = np.mgrid[:g, :g]
            ctr = np.stack([xs, ys], -1).reshape(-1, 2).astype(np.float32) * stride
            ctr = np.repeat(ctr, 2, axis=0)
            m = scores >= thr
            if not m.any():
                continue
            c = ctr[m]; b = bb[m]; k = kp[m]; s = scores[m]
            box = np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], 1)
            kps = np.stack([c[:, [0]] + k[:, 0::2], c[:, [1]] + k[:, 1::2]], -1) if False else \
                np.stack([c[:, 0:1] + k[:, 0::2], c[:, 1:2] + k[:, 1::2]], -1)
            boxes.append(np.hstack([box, s[:, None]])); kpss.append(kps)
        if not boxes:
            return None
        boxes = np.vstack(boxes); kpss = np.vstack(kpss)
        keep = _nms(boxes)
        boxes, kpss = boxes[keep], kpss[keep] / r
        i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        return kpss[i].astype(np.float32)

    def embed_image(self, bgr):
        """Returns (unit-norm 512-d embedding, aligned 112x112 BGR crop) or (None, None) if no face."""
        kps = self.detect(bgr)
        if kps is None:
            return None, None
        M, _ = cv2.estimateAffinePartial2D(kps, ARC, method=cv2.LMEDS)
        crop = cv2.warpAffine(bgr, M, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = self.rec.run(None, {self.rin: blob})[0][0]
        return e / np.linalg.norm(e), crop
