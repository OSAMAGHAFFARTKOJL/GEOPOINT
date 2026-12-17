"""ModelNet10 loading, area-weighted point sampling, and local geometric features.

The raw dataset is a set of triangle meshes in OFF format. For each mesh we sample
a fixed number of points on the surface (probability proportional to triangle area)
and then, for the geometry-augmented model, compute per-point local features from the
k nearest neighbours: the three normalised eigenvalues of the local covariance
(linearity, planarity, scattering) and the surface normal. Sampled clouds are cached
to .npy so the parsing and feature computation run only once.
"""
import os
import glob
import numpy as np

CLASSES = ["bathtub", "bed", "chair", "desk", "dresser",
           "monitor", "night_stand", "sofa", "table", "toilet"]


def read_off(path):
    """Read an OFF mesh. Returns (vertices Nx3, faces Mx3)."""
    with open(path, "r", errors="ignore") as fh:
        first = fh.readline().strip()
        if first == "OFF":
            counts = fh.readline().strip()
        elif first.startswith("OFF"):
            # malformed header: counts are glued to the OFF token
            counts = first[3:].strip()
        else:
            raise ValueError("not an OFF file: %s" % path)
        nv, nf = (int(x) for x in counts.split()[:2])
        verts = np.array([[float(x) for x in fh.readline().split()[:3]]
                          for _ in range(nv)], dtype=np.float64)
        faces = []
        for _ in range(nf):
            parts = fh.readline().split()
            k = int(parts[0])
            idx = [int(x) for x in parts[1:1 + k]]
            # triangulate polygons as a fan
            for j in range(1, k - 1):
                faces.append([idx[0], idx[j], idx[j + 1]])
        return verts, np.array(faces, dtype=np.int64)


def sample_surface(verts, faces, n_points, rng):
    """Area-weighted uniform sampling of n_points on the mesh surface."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = areas.sum()
    if total <= 0:
        probs = np.ones(len(faces)) / len(faces)
    else:
        probs = areas / total
    pick = rng.choice(len(faces), size=n_points, p=probs)
    u = rng.random((n_points, 1))
    w = rng.random((n_points, 1))
    over = (u + w) > 1.0
    u[over] = 1.0 - u[over]
    w[over] = 1.0 - w[over]
    pts = v0[pick] + u * (v1[pick] - v0[pick]) + w * (v2[pick] - v0[pick])
    return pts.astype(np.float32)


def normalize_unit_sphere(pts):
    pts = pts - pts.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 0:
        pts = pts / scale
    return pts.astype(np.float32)


def geometric_features(pts, k=16):
    """Per-point local features from k nearest neighbours.

    Returns an (N, 6) array: linearity, planarity, scattering, and the 3 normal
    components. Linearity/planarity/scattering are the standard eigenvalue features
    (Weinmann et al.) built from the covariance of each point's neighbourhood.
    """
    n = pts.shape[0]
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=2)
    nn = np.argsort(d2, axis=1)[:, :k]            # (N, k) indices
    neigh = pts[nn]                               # (N, k, 3)
    mean = neigh.mean(axis=1, keepdims=True)
    cen = neigh - mean
    cov = np.einsum("nki,nkj->nij", cen, cen) / k  # (N, 3, 3)
    evals, evecs = np.linalg.eigh(cov)            # ascending
    evals = evals[:, ::-1]                         # l1 >= l2 >= l3
    evecs = evecs[:, :, ::-1]
    l1 = np.clip(evals[:, 0], 1e-9, None)
    l2 = evals[:, 1]
    l3 = np.clip(evals[:, 2], 0.0, None)
    linearity = (l1 - l2) / l1
    planarity = (l2 - l3) / l1
    scattering = l3 / l1
    normals = evecs[:, :, 2]                       # smallest-eigenvalue vector
    normals *= np.sign(normals[:, 2:3] + 1e-9)    # orient consistently (+z)
    feat = np.stack([linearity, planarity, scattering], axis=1)
    return np.concatenate([feat, normals], axis=1).astype(np.float32)


def build_split(root, split, n_points, k, cache_dir, limit_per_class=None):
    """Sample every mesh in a split, compute features, cache and return arrays.

    Returns xyz (S, N, 3), geo (S, N, 6), labels (S,).
    """
    os.makedirs(cache_dir, exist_ok=True)
    tag = "%s_n%d_k%d" % (split, n_points, k)
    if limit_per_class:
        tag += "_lim%d" % limit_per_class
    cx = os.path.join(cache_dir, tag + "_xyz.npy")
    cg = os.path.join(cache_dir, tag + "_geo.npy")
    cl = os.path.join(cache_dir, tag + "_lab.npy")
    if os.path.exists(cx) and os.path.exists(cg) and os.path.exists(cl):
        return np.load(cx), np.load(cg), np.load(cl)
    rng = np.random.default_rng(0 if split == "train" else 1)
    XYZ, GEO, LAB = [], [], []
    for ci, cname in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(root, cname, split, "*.off")))
        if limit_per_class:
            files = files[:limit_per_class]
        for fi, f in enumerate(files):
            try:
                verts, faces = read_off(f)
                if len(faces) == 0:
                    continue
                pts = sample_surface(verts, faces, n_points, rng)
                pts = normalize_unit_sphere(pts)
                geo = geometric_features(pts, k=k)
            except Exception as exc:
                print("skip", f, repr(exc)[:80], flush=True)
                continue
            XYZ.append(pts)
            GEO.append(geo)
            LAB.append(ci)
        print("  %s %-12s %d clouds" % (split, cname, len(LAB)), flush=True)
    XYZ = np.stack(XYZ)
    GEO = np.stack(GEO)
    LAB = np.array(LAB, dtype=np.int64)
    np.save(cx, XYZ)
    np.save(cg, GEO)
    np.save(cl, LAB)
    return XYZ, GEO, LAB
