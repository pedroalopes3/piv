import pathlib
import glob, os
import numpy as np
import scipy.io
from scipy.io import loadmat, savemat
import re
import matplotlib.pyplot as plt

IMG_EXT = {".jpg", ".jpeg", ".png"}


def list_images(folder):
    # sort images by number
    key = lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]
    return sorted((p for p in pathlib.Path(folder).iterdir() if p.suffix.lower() in IMG_EXT), key=key)


def find_reference(refdir):
    t = pathlib.Path(refdir) / "templateimg.jpg"
    return t if t.exists() else list_images(refdir)[0]

def load_features(mat_path):
    kp = loadmat(mat_path)["kp"]    # (2+128, N)
    xy = kp[:2].T                    # (N, 2) coordinates
    D = kp[2:].T                     # (N, 128) descriptors
    return xy, D

def matching(path_feature_dir, index, xy_ref, D_ref):
    xy, D = load_features(os.path.join(path_feature_dir, f"frame_{index + 1:04d}.mat"))
    return match_features(xy, D, xy_ref, D_ref)


def match_features(xy, D, xy_ref, D_ref):

    if len(xy) < 2 or len(xy_ref) < 2:  # needs at least 2 points to match
        return np.zeros((0, 2)), np.zeros((0, 2))
    min_sim=0.75
    ratio=0.85  # best match must be clearly better than the second best

    # normalize each descriptor to length 1
    descriptor_frame = D / np.linalg.norm(D, axis=1, keepdims=True)
    descriptor_reference = D_ref / np.linalg.norm(D_ref, axis=1, keepdims=True)

    # similarity between every pair (1 = identical)
    S = descriptor_frame @ descriptor_reference.T                      # (N1, N2)

    # best match in each direction
    best12 = np.argmax(S, axis=1)      # for each point in 1, best in 2
    best21 = np.argmax(S, axis=0)      # for each point in 2, best in 1

    idx1 = []
    idx2 = []
    for i in range(len(descriptor_frame)):
        j = best12[i]

        # mutual check: j must also choose i
        if best21[j] != i:
            continue

        # similarity must be high enough
        if S[i, j] < min_sim:
            continue

        # ratio test: best must be clearly better than the second best
        row = np.sort(S[i])            # ascending
        d_best = np.sqrt(2 - 2 * row[-1])
        d_second = np.sqrt(2 - 2 * row[-2])
        if d_best > ratio * d_second:
            continue

        idx1.append(i)
        idx2.append(j)

    matches_frame = np.array(idx1, dtype=int)
    matches_ref = np.array(idx2, dtype=int)

    pts_frame = xy[matches_frame]      # (M, 2) points in the frame
    pts_ref = xy_ref[matches_ref]    # (M, 2) same points in the reference
    
    return pts_frame, pts_ref


def project(H, pts):
    # pts (N,2) -> apply H -> back to pixels
    ones = np.ones((len(pts), 1))
    p = np.hstack([pts, ones]) @ H.T
    return p[:, :2] / p[:, 2:3]


def collinear(p, min_area=50):
    # True if any 3 of the 4 points are almost on one line
    for a, b, c in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
        v1 = p[b] - p[a]
        v2 = p[c] - p[a]
        area = abs(v1[0] * v2[1] - v1[1] * v2[0]) / 2
        if area < min_area:
            return True
    return False

def ransac(pts_frame, pts_ref, n_iter=1000, thresh=3.0):
    n = len(pts_frame)
    best_inliers = np.zeros(n, dtype=bool)
    if n < 4:
        return best_inliers

    for _ in range(n_iter):
        sample = np.random.choice(n, 4, replace=False)
        if collinear(pts_frame[sample]) or collinear(pts_ref[sample]):
            continue
        H_test = homogrophy(pts_frame[sample], pts_ref[sample])   # hypothesis
        err = np.linalg.norm(project(H_test, pts_frame) - pts_ref, axis=1)
        inliers = err < thresh
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    return best_inliers


def homogrophy(matches_0, matches_1):

        # normalizar pixeis com z-score em vez de hartley
        norm_matches_camera0 = []
        norm_matches_camera1 = []

        # matrizes de transformação:
        # T2D - pixel → pixel normalizado 3x3
        # T3D - ponto 3D → ponto 3D normalizado 4x4

        pixels_camera0 = np.array(matches_0)
        pixels_camera1 = np.array(matches_1)

        T2D0 = np.array([[1 / np.std(pixels_camera0, axis=0)[0], 0, -np.mean(pixels_camera0, axis=0)[0] / np.std(pixels_camera0, axis=0)[0]],
                        [0, 1 / np.std(pixels_camera0, axis=0)[1], -np.mean(pixels_camera0, axis=0)[1] / np.std(pixels_camera0, axis=0)[1]],
                          [0, 0, 1]])

        T2D1 = np.array([[1 / np.std(pixels_camera1, axis=0)[0], 0, -np.mean(pixels_camera1, axis=0)[0] / np.std(pixels_camera1, axis=0)[0]],
                        [0, 1 / np.std(pixels_camera1, axis=0)[1], -np.mean(pixels_camera1, axis=0)[1] / np.std(pixels_camera1, axis=0)[1]],
                        [0, 0, 1]])

        # normalizar os matches 2D usando as matrizes de transformação T2D
        for i in range(len(pixels_camera0)):
            u, v = pixels_camera0[i][0], pixels_camera0[i][1]
            pixel_homogeneous = np.array([u, v, 1])
            pixel_normalized = T2D0 @ pixel_homogeneous
            norm_matches_camera0.append(pixel_normalized[:2])  # Only take the first two coordinates

        for i in range(len(pixels_camera1)):
            u, v = pixels_camera1[i][0], pixels_camera1[i][1]
            pixel_homogeneous = np.array([u, v, 1])
            pixel_normalized = T2D1 @ pixel_homogeneous
            norm_matches_camera1.append(pixel_normalized[:2])  # Only take the first two coordinates

        # Construir matriz M (2*N x 9) com os matches normalizados
        M = np.zeros((2 * len(norm_matches_camera0), 9))
        for i in range(len(norm_matches_camera0)):
            u0_norm, v0_norm = norm_matches_camera0[i]
            u1_norm, v1_norm = norm_matches_camera1[i]
            vector1 = np.array([u0_norm, v0_norm, 1, 0, 0, 0, -u1_norm * u0_norm, -u1_norm * v0_norm, -u1_norm ])
            vector2 = np.array([0, 0, 0, u0_norm, v0_norm, 1, -v1_norm * u0_norm, -v1_norm * v0_norm, -v1_norm])


            # construir matrix M (2*N x 9)  N numero de matches
            M[2 * i, :] = vector1
            M[2 * i + 1, :] = vector2

        # Usar SVD para resolver M = U * S * V^T
        U, S, Vt = np.linalg.svd(M)

        # H_0 é o último vetor de V (ou a última linha de V^T)
        H_0 = Vt[-1].reshape(3, 3)

        # Desnormalizar H_0 para obter a matriz de projeção final
        H = np.linalg.inv(T2D1) @ H_0 @ T2D0

        #print("\nHomografia (H):\n", H)

        # normalizar para que h[2, 2] = 1
        scale = H[2, 2]
        H = H / scale

        #print("\nHomografia normalizada (H):\n", H)

        return H

def to_gray(img):
    # any image from plt.imread -> float gray in [0, 1]
    img = img.astype(float)
    if img.max() > 1:
        img = img / 255
    return img if img.ndim == 2 else img[..., :3].mean(axis=2)


def warp_to_ref(frame, H, shape, step=2):
    # nearest-neighbour warp of a gray frame onto the reference grid (H: frame -> reference)
    # every `step`-th reference pixel only, to stay fast; NaN where the frame has no pixel
    v, u = np.mgrid[0:shape[0]:step, 0:shape[1]:step]
    with np.errstate(divide="ignore", invalid="ignore"):
        src = project(np.linalg.inv(H), np.column_stack([u.ravel(), v.ravel()]).astype(float))
    ok = np.isfinite(src).all(axis=1)
    x = np.full(len(src), -1)
    y = np.full(len(src), -1)
    x[ok], y[ok] = np.round(src[ok, 0]).astype(int), np.round(src[ok, 1]).astype(int)
    ok &= (x >= 0) & (x < frame.shape[1]) & (y >= 0) & (y < frame.shape[0])
    out = np.full(len(src), np.nan)
    out[ok] = frame[y[ok], x[ok]]
    return out.reshape(u.shape)

def show_matches(ref_path, frame_path, pts_ref, pts_frame, inliers, delay_s=5.0):
    """Matched points on each image, side by side, no lines.
    Each match gets the same colour in both images, picked from its position in the reference
    (left->right = red, top->bottom = green), so correct matches form the same smooth colour
    pattern in both pictures and a wrong match is a dot of the "wrong" colour.
    Inliers = filled dots, outliers = small x."""
    ref, frame = plt.imread(ref_path), plt.imread(frame_path)
    colour = np.column_stack([pts_ref[:, 0] / ref.shape[1], pts_ref[:, 1] / ref.shape[0],
                              np.full(len(pts_ref), 0.6)]).clip(0, 1)

    fig = plt.figure("matches", figsize=(16, 5))   # same name = reuses the window
    fig.clf()
    axes = fig.subplots(1, 2)
    for a, img, pts, name in ((axes[0], ref, pts_ref, "reference"),
                              (axes[1], frame, pts_frame, pathlib.Path(frame_path).name)):
        a.imshow(img)
        a.scatter(pts[inliers, 0], pts[inliers, 1], c=colour[inliers], s=14, edgecolors="k", linewidths=0.3)
        a.scatter(pts[~inliers, 0], pts[~inliers, 1], c=colour[~inliers], s=12, marker="x", linewidths=0.8)
        a.set_title(name)
        a.axis("off")
    fig.suptitle(f"{inliers.sum()}/{len(inliers)} matches are inliers  (dot = inlier, x = outlier, same colour = same match)")
    fig.tight_layout()
    plt.pause(delay_s)


## by amigo claudio - the full quality check (overlay, residuals, coverage, histogram); not called for now
def show_match_quality(ref_path, frame_path, pts_ref, pts_frame, inliers, H, thresh=3.0,
                       max_lines=80, grid=4, arrow_gain=20, delay_s=5.0):
    """One window, four views that each answer a different question:
    top          : WHICH matches were kept - a sample of inlier lines coloured by error, outliers as red x
    bottom-left  : IS H RIGHT - frame warped onto the reference, red = reference, cyan = warped frame;
                   aligned lines turn gray/white, a wrong H shows red/cyan double edges
    bottom-middle: WHERE does H fit - residual arrows (x arrow_gain) on the reference, and how many of
                   the grid x grid cells hold inliers (inliers bunched in one corner = H unreliable elsewhere)
    bottom-right : HOW WELL - histogram of reprojection errors of all matches against the RANSAC threshold
    """
    ref, frame = to_gray(plt.imread(ref_path)), to_gray(plt.imread(frame_path))
    has_H = H is not None and np.isfinite(H).all()
    err = np.linalg.norm(project(H, pts_frame) - pts_ref, axis=1) if has_H and len(pts_frame) else np.zeros(len(pts_frame))
    n_in, n = int(inliers.sum()), len(inliers)

    fig = plt.figure("matches", figsize=(16, 9))   # same name = reuses the window
    fig.clf()
    ax = fig.subplot_mosaic([["pairs"] * 3, ["blend", "resid", "hist"]], height_ratios=[1.2, 1])

    # 1. side by side, sampled inlier lines coloured by error, outliers as points only
    offset = ref.shape[1]
    canvas = np.full((max(ref.shape[0], frame.shape[0]), offset + frame.shape[1]), np.nan)
    canvas[:ref.shape[0], :offset] = ref
    canvas[:frame.shape[0], offset:] = frame
    a = ax["pairs"]
    a.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    idx = np.flatnonzero(inliers)
    if len(idx) > max_lines:
        idx = idx[np.linspace(0, len(idx) - 1, max_lines).astype(int)]
    colours = plt.cm.viridis(np.clip(err[idx] / thresh, 0, 1))
    for k, c in zip(idx, colours):
        a.plot([pts_ref[k, 0], pts_frame[k, 0] + offset], [pts_ref[k, 1], pts_frame[k, 1]], color=c, lw=0.8)
    a.scatter(pts_ref[~inliers, 0], pts_ref[~inliers, 1], c="red", marker="x", s=10, lw=0.8)
    a.scatter(pts_frame[~inliers, 0] + offset, pts_frame[~inliers, 1], c="red", marker="x", s=10, lw=0.8)
    a.set_title(f"{pathlib.Path(frame_path).name}: {n_in}/{n} inliers ({100 * n_in / max(n, 1):.0f} %)"
                f" - showing {len(idx)} inlier lines (dark = small error), red x = outliers")
    a.axis("off")

    # 2. red/cyan overlay of the reference and the warped frame
    a = ax["blend"]
    if has_H:
        warped = np.nan_to_num(warp_to_ref(frame, H, ref.shape), nan=0)
        r = ref[::2, ::2]
        a.imshow(np.dstack([r, warped, warped]))
        a.set_title("overlay: red = reference, cyan = warped frame\ndouble edges = wrong H")
    else:
        a.text(0.5, 0.5, "no homography\n(too few inliers)", ha="center", va="center", transform=a.transAxes)
    a.axis("off")

    # 3. residual arrows and spatial coverage on the reference
    a = ax["resid"]
    a.imshow(ref, cmap="gray", vmin=0, vmax=1)
    gh, gw = ref.shape[0] / grid, ref.shape[1] / grid
    cells = set(zip((pts_ref[inliers, 1] // gh).astype(int), (pts_ref[inliers, 0] // gw).astype(int)))
    for i in range(grid):
        for j in range(grid):
            if (i, j) not in cells:
                a.add_patch(plt.Rectangle((j * gw, i * gh), gw, gh, color="red", alpha=0.15))
    if has_H and n_in:
        d = (project(H, pts_frame[inliers]) - pts_ref[inliers]) * arrow_gain
        a.quiver(pts_ref[inliers, 0], pts_ref[inliers, 1], d[:, 0], d[:, 1], err[inliers],
                 cmap="viridis", clim=(0, thresh), angles="xy", scale_units="xy", scale=1, width=0.004)
    a.set_title(f"residuals x{arrow_gain}, coverage {len(cells)}/{grid * grid} cells\n(red cells = no inlier)")
    a.axis("off")

    # 4. error histogram
    a = ax["hist"]
    if has_H and n:
        cap = 4 * thresh
        a.hist(np.minimum(err[~inliers], cap), bins=40, range=(0, cap), color="red", alpha=0.6, label="outliers")
        a.hist(err[inliers], bins=40, range=(0, cap), color="tab:green", alpha=0.8, label="inliers")
        a.axvline(thresh, color="k", ls="--", lw=1, label=f"threshold {thresh:g} px")
        a.set_xlabel(f"reprojection error [px] (values over {cap:g} piled at the end)")
        a.legend(fontsize=8)
        med = np.median(err[inliers]) if n_in else np.nan
        a.set_title(f"median inlier error {med:.2f} px")
    a.set_ylabel("matches")

    fig.tight_layout()
    plt.pause(delay_s)




def estimate(pts_frame, pts_ref, min_inliers):
    """RANSAC + DLT on the inliers. Returns (H, n_inliers), H = None if it is not trustworthy."""
    inliers = ransac(pts_frame, pts_ref)
    n = int(inliers.sum())
    if n < min_inliers:
        return None, n, inliers
    H = homogrophy(pts_frame[inliers], pts_ref[inliers])
    # re-score with the final H and refit once on the enlarged inlier set
    err = np.linalg.norm(project(H, pts_frame) - pts_ref, axis=1)
    inliers = err < 3.0
    if inliers.sum() >= n:
        H = homogrophy(pts_frame[inliers], pts_ref[inliers])
        n = int(inliers.sum())
    if not plausible(H):
        return None, n, inliers
    return H, n, inliers


def plausible(H, max_scale=8.0):
    # reject degenerate / mirrored / exploding homographies
    if not np.isfinite(H).all():
        return False
    det = np.linalg.det(H[:2, :2])
    return 1 / max_scale ** 2 < det < max_scale ** 2


def part1(path_to_refdir, path_images_dir, path_feature_dir, path_output_dir, show=False):
    """Hybrid tracking with keyframes (re-anchoring), not frame-to-frame chaining:

    1. try the frame directly against the reference          -> H = H_direct        (no drift)
    2. if that fails, match it to the current KEYFRAME k      -> H = H_k @ H_(i->k)
       (a keyframe is a past frame whose H to the reference is known)
    3. if that also fails, keep the last good H (frame without usable features: cut,
       close-up, ...) and report it.
    Every frame that succeeds becomes the new keyframe candidate, but a new keyframe is only
    adopted when the current one stops working, so the chain grows by one link per
    keyframe change, not per frame. Every direct success resets the chain to length 1.
    show=True: matplotlib window with the matches of each frame (main1.py --show)
    """
    MIN_DIRECT = 30        # inliers to trust a direct match to the reference
    MIN_KEY = 20           # inliers to trust a match to the keyframe

    out_dir = pathlib.Path(path_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat = pathlib.Path(path_feature_dir)

    images = list_images(path_images_dir)                     # frame i <-> frame_{i+1:04d}.mat
    xy_ref, D_ref = load_features(feat / "templateimg.mat")

    key = None             # (xy, D, H_key->ref, chain length, image) of the current keyframe
    last_ok = None         # (xy, D, H, chain) of the last frame that was estimated
    H_last = np.eye(3)     # output when nothing works and nothing was found yet
    log = []

    for i in range(len(images)):
        xy, D = load_features(feat / f"frame_{i + 1:04d}.mat")
        pts_frame, pts_ref = match_features(xy, D, xy_ref, D_ref)
        H, n, inliers = estimate(pts_frame, pts_ref, MIN_DIRECT)
        status, chain = "direct", 0

        if H is None and key is not None:
            H, status, chain, n, pf, pr, inl = via_key(xy, D, key, MIN_KEY)
            if H is None and last_ok is not None and last_ok[3] < 10 and last_ok is not key:
                # current keyframe lost: promote the last good frame to keyframe and retry
                key = last_ok
                H, status, chain, n, pf, pr, inl = via_key(xy, D, key, MIN_KEY)
            if H is not None:
                pts_frame, pts_ref, inliers = pf, pr, inl

        if H is None:
            H, status = H_last, "hold" if last_ok is not None else "none"
        else:
            H_last = H
            last_ok = (xy, D, H, chain, images[i])
            if status == "direct" or key is None:
                key = last_ok                                  # direct frames are the best keyframes

        log.append(f"frame {i + 1:04d}  {images[i].name:<24} {status:<7} inliers={n:<5} chain={chain}")
        print(log[-1])
        if show:
            show_matches(find_reference(path_to_refdir) if status != "key" else key[4],
                         images[i], pts_ref, pts_frame, inliers)
        savemat(out_dir / f"homography_{i + 1:04d}.mat", {"H": H})

    (out_dir / "tracking_log.txt").write_text("\n".join(log) + "\n")
    counts = {s: sum(f" {s} " in l for l in log) for s in ("direct", "key", "hold", "none")}
    print("summary:", counts)


def via_key(xy, D, key, min_inliers):
    """Frame -> keyframe homography, composed with keyframe -> reference."""
    pf, pk = match_features(xy, D, key[0], key[1])
    H_ik, n, inl = estimate(pf, pk, min_inliers)
    if H_ik is None:
        return None, "key", 0, n, pf, pk, inl
    H = key[2] @ H_ik
    H = H / H[2, 2]
    if not plausible(H):
        return None, "key", 0, n, pf, pk, inl
    return H, "key", key[3] + 1, n, pf, pk, inl
