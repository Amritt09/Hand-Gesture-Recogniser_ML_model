import numpy as np

def build_features(landmarks):

    pts = np.array([[p.x, p.y, p.z] for p in landmarks]).reshape(21,3)

    # 1️⃣ wrist origin normalize
    pts = pts - pts[0]

    # 2️⃣ scale normalize
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 0:
        pts = pts / scale

    # 3️⃣ distance features
    def dist(a,b):
        return np.linalg.norm(pts[a]-pts[b])

    dists = [
        dist(4,8),
        dist(8,12),
        dist(12,16),
        dist(16,20)
    ]

    # 4️⃣ angle features
    def angle(a,b,c):
        ba = pts[a]-pts[b]
        bc = pts[c]-pts[b]
        cosang = np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc)+1e-6)
        return np.arccos(np.clip(cosang,-1,1))

    angles = [
        angle(5,6,7),
        angle(9,10,11),
        angle(13,14,15),
        angle(17,18,19)
    ]

    return np.concatenate([pts.flatten(), dists, angles])
