import pathlib
import sys
import cv2
import numpy as np
import scipy.io
from part1 import part1, list_images, find_reference


def feature_extraction(image_path, out_path, sift):
    # same as pivist/features: SIFT on the RGB frame, default cv2.SIFT_create() parameters
    img = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    kps, desc = sift.detectAndCompute(img, None)
    if kps and desc is not None:
        pts = np.array([k.pt for k in kps], dtype=np.float32).T          # (2, N)
        kp = np.concatenate((pts, desc.T.astype(np.float32)), axis=0)    # (130, N)
    else:
        kp = np.zeros((130, 0), dtype=np.float32)
    scipy.io.savemat(out_path, {"kp": kp})


def main():
    show = "--show" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--show"]
    if len(args) != 4:
        raise SystemExit(__doc__)
    refdir, images_dir, feature_dir, output_dir = args
    feature_dir = pathlib.Path(feature_dir)
    feature_dir.mkdir(parents=True, exist_ok=True)

    sift = cv2.SIFT_create()
    ref = find_reference(refdir)
    images = list_images(images_dir)
    print(f"reference {ref}, {len(images)} frames")
    feature_extraction(ref, feature_dir / "templateimg.mat", sift)
    for i, image_path in enumerate(images):
        feature_extraction(image_path, feature_dir / f"frame_{i + 1:04d}.mat", sift)

    part1(refdir, images_dir, str(feature_dir), output_dir, show=show)


if __name__ == "__main__":
    main()
