"""WiFaKey-style biometric key demo: face -> fuzzy commitment (BCH) -> key that unlocks a note.

Pipeline: SCRFD face detection + 5-point alignment -> ResNet-50 ArcFace embedding (free pretrained InsightFace)
-> per-user most reliable bits -> BCH fuzzy commitment with soft-decision retry. Research demo, not a security product.
"""
import base64, hashlib, json, os, sys, time
import numpy as np, streamlit as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzzy_core import enroll_embeddings, recover_embedding

st.set_page_config(page_title="Biometric key demo", page_icon="🔐", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
STATS = np.load(os.path.join(HERE, "stats.npz")); MEAN, STD = STATS["mean"], STATS["std"]


@st.cache_resource(show_spinner="Loading the face model (first run downloads about 290 MB, then it is cached)...")
def engine():
    import face_engine
    return face_engine.FaceEngine()


def read_images(files):
    import cv2
    out = []
    for f in files:
        arr = np.frombuffer(f.getvalue(), np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is not None:
            out.append((f.name, im))
    return out


def fernet_for(key: bytes):
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"note" + key).digest()))


st.title("🔐 Biometric key demo")
st.caption("Your face recreates a cryptographic key, no key is stored. Free pretrained models, runs on CPU. "
           "Research demo: the key has 64 bits, which is not enough for real security.")
tab_self, tab_enroll, tab_unlock, tab_about = st.tabs(["1-click self test", "Enroll with photos", "Unlock with a photo", "Results and limits"])

with tab_self:
    st.subheader("What this demo is")
    st.write("Normally a password or key has to be stored somewhere. Here **nothing is stored**: a random 64-bit key is bound to a face "
             "(a fuzzy commitment). Later, a **new photo of the same person** is close enough to rebuild the same key, while a photo of "
             "someone else is not. The server only keeps public helper data, which reveals neither the key nor the face.")
    st.markdown("**What the test does:** it enrolls one person from 10 photos, then tries 10 other photos of that person and 20 photos of "
                "other people against the stored helper data. Success means the same person gets the key back and others get nothing.")
    st.subheader("Example output (saved run)")
    st.caption("This is a saved example from a real run of this test on Person #49 (test split), not computed live right now.")
    m1, m2 = st.columns(2)
    m1.metric("Same person, new photos", "10 of 10 recovered the key")
    m2.metric("Other people", "0 of 20 got a key")
    st.markdown("- **10 of 10:** all new photos of the enrolled person rebuilt the exact same key.\n"
                "- **0 of 20:** none of the 20 other people got any key, so there were no false accepts in this run.\n"
                "- Across all 21 test people the evaluation measured 96.7% success and 0 false accepts (see the Results tab).")
    st.warning("Disclaimer: running this live, or with your own photos, takes a long time on the free server "
               "(the saved run took about 12 minutes). Only do it if you are willing to wait and keep the tab open. "
               "The key has 64 bits, so this is a research demo and not real security.")
    with st.expander("Run it live yourself (slow)"):
        d = np.load(os.path.join(HERE, "..", "lfw_emb_aligned.npz")); E = d["r50_al"].astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True); Y = d["y"]
        test_people = np.random.RandomState(0).permutation(Y.max() + 1)[41:]  # same split as the evaluation: test people
        person = st.selectbox("Person (test split)", [int(p) for p in test_people], format_func=lambda p: f"Person #{p}")
        if st.button("Enroll and test"):
            st.info("Running about 30 key-recovery attempts, on the free server the first run can take 10 minutes or more. Please keep this tab open.")
            idx = np.where(Y == person)[0]
            t = time.time(); key, pub = enroll_embeddings(E[idx[:10]], MEAN, STD)
            st.success(f"Enrolled from 10 photos. Random key {key.hex()[:16]}... bound to the face with {len(pub['helper'])//2} bytes of public helper data.")
            genuine = idx[10:20]; ok = sum(recover_embedding(E[i], pub, MEAN, STD) == key for i in genuine)
            others = [i for q in test_people if q != person for i in np.where(Y == q)[0][:1]]
            fa = sum(recover_embedding(E[i], pub, MEAN, STD) is not None for i in others)
            c1, c2 = st.columns(2)
            c1.metric("Same person, new photos", f"{ok} of {len(genuine)} recovered the key")
            c2.metric("Other people", f"{fa} of {len(others)} got a key")
            st.caption(f"Took {time.time()-t:.0f}s. Across all 21 test people the evaluation measured 96.7% success and 0 false accepts (see Results tab).")

with tab_enroll:
    st.write("Upload **5 to 15 clear photos of one person** (10 is best, varied lighting and angle helps). Photos stay in this session only.")
    files = st.file_uploader("Enrollment photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="enr")
    note = st.text_area("Secret note to lock", "This note can only be opened with the enrolled face.")
    if st.button("Create key and lock the note", disabled=len(files) < 5):
        eng = engine(); embs, crops = [], []
        for name, im in read_images(files):
            e, c = eng.embed_image(im)
            if e is None:
                st.warning(f"No face found in {name}, skipped.")
            else:
                embs.append(e); crops.append(c[:, :, ::-1])
        if len(embs) < 5:
            st.error("Need at least 5 usable photos.")
        else:
            key, pub = enroll_embeddings(np.array(embs), MEAN, STD)
            token = fernet_for(key).encrypt(note.encode()).decode()
            bundle = dict(helper=pub, ciphertext=token, photos_used=len(embs))
            st.session_state["bundle"] = bundle
            st.image(crops[:10], width=90, caption=[f"#{i+1}" for i in range(min(10, len(crops)))])
            st.success(f"Locked using {len(embs)} photos. Download the enrollment file and keep it: it is public helper data plus the encrypted note, it does not contain the key or your face.")
            st.download_button("Download enrollment file", json.dumps(bundle), "enrollment.json", "application/json")

    st.caption("No photos handy?")
    if st.button("⚡ Try demo enrollment photos", help="Loads bundled photos of one person from the public LFW dataset and locks the note"):
        demo_dir = os.path.join(HERE, "demo_photos")
        try:
            demo_names = sorted(n for n in os.listdir(demo_dir) if n.startswith("enroll_"))
        except OSError:
            demo_names = []
        if not demo_names:
            st.warning("Demo photos are not bundled in this deployment.")
        else:
            st.info("First run downloads the face model (about 290 MB), this can take a few minutes on the free server.")
            import cv2
            eng = engine()
            embs, crops = [], []
            for n in demo_names:
                im = cv2.imread(os.path.join(demo_dir, n))
                if im is None:
                    continue
                e, c = eng.embed_image(im)
                if e is None:
                    st.warning(f"No face found in {n}, skipped.")
                else:
                    embs.append(e); crops.append(c[:, :, ::-1])
            if len(embs) < 5:
                st.error("Need at least 5 usable photos.")
            else:
                key, pub = enroll_embeddings(np.array(embs), MEAN, STD)
                token = fernet_for(key).encrypt(note.encode()).decode()
                st.session_state["bundle"] = dict(helper=pub, ciphertext=token, photos_used=len(embs))
                st.image(crops[:10], width=90, caption=[f"#{i+1}" for i in range(min(10, len(crops)))])
                st.success(f"Locked using {len(embs)} bundled demo photos of the same LFW person. "
                           "Open the 'Unlock with a photo' tab and press 'Try a demo unlock photo'.")

with tab_unlock:
    st.write("Upload a **new photo** of the person. If it is close enough to the enrolled face, the key is recreated and the note opens.")
    up = st.file_uploader("Enrollment file (optional if you just enrolled in this session)", type=["json"], key="enf")
    photo = st.file_uploader("Photo to try", type=["jpg", "jpeg", "png"], key="try")
    bundle = json.loads(up.getvalue()) if up else st.session_state.get("bundle")
    if st.button("Try to unlock", disabled=not (photo and bundle)):
        e, c = engine().embed_image(read_images([photo])[0][1])
        if e is None:
            st.error("No face found in that photo.")
        else:
            st.image(c[:, :, ::-1], width=112, caption="aligned face")
            key = recover_embedding(e, bundle["helper"], MEAN, STD)
            if key is None:
                st.error("No key: this face is not close enough to the enrolled one.")
            else:
                st.success("Key recovered. Note: " + fernet_for(key).decrypt(bundle["ciphertext"].encode()).decode())

    if st.button("⚡ Try a demo unlock photo", help="Loads a bundled new photo of the demo person and tries to unlock"):
        demo_photo = os.path.join(HERE, "demo_photos", "probe.jpg")
        if not os.path.exists(demo_photo):
            st.warning("Demo photo is not bundled in this deployment.")
        elif not bundle:
            st.warning("Enroll first: the Enroll tab has a matching demo enrollment button.")
        else:
            import cv2
            e, c = engine().embed_image(cv2.imread(demo_photo))
            if e is None:
                st.error("No face found in the demo photo.")
            else:
                st.image(c[:, :, ::-1], width=112, caption="aligned face")
                key = recover_embedding(e, bundle["helper"], MEAN, STD)
                if key is None:
                    st.error("No key: the demo photo is not close enough to the enrolled face.")
                else:
                    st.success("Key recovered. Note: " + fernet_for(key).decrypt(bundle["ciphertext"].encode()).decode())

with tab_about:
    st.markdown("""
**How it works.** A face model turns a photo into 512 numbers. The most stable 127 bits of the enrolled person (chosen per person, list is public)
become a codeword mask: a random 64-bit secret is encoded with a BCH error-correcting code and XORed with those bits to make public helper data.
A new photo of the same person flips only a few bits, so the code corrects them and the same secret comes back. If plain decoding fails, the 4 least reliable
bits are flipped in every combination and decoding is retried (soft-decision).

**Measured (held-out LFW people, 21 test people, 367 genuine and 1680 impostor attempts, false accepts 0):**

| Key bits | Genuine success |
|---|---|
| 50 | 97.5% |
| 64 (this demo) | 96.7% |
| 87 | 88.6% |
| 131 | 66.2% |

Before the pretrained ResNet-50 and alignment, the same project recovered 29-bit keys 18% of the time.

**Limits, plainly.** 64 bits is the key length, not the security level: face bits are correlated and the helper data leaks some. LFW is an easy, cooperative dataset
and the model may have seen some of its identities, so real-world accuracy is lower. 21 test people is small. 0 false accepts in 1680 tries bounds the rate, it does not prove zero.
Use as a research demo only. Source and full results: github.com/Dolphiny-1412/Biometric-ecryption (wifakey-v2).
""")
