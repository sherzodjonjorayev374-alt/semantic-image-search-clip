"""Build a CLIP embedding index for a folder of images."""
import argparse, os

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default="clip-ViT-B-32")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    paths = [os.path.join(r, f) for r, _, fs in os.walk(a.folder) for f in fs if f.lower().endswith(EXT)]
    if not paths:
        raise SystemExit("No images found")
    model = SentenceTransformer(a.model)
    embs = []
    for i in range(0, len(paths), a.bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + a.bs]]
        embs.append(model.encode(imgs, normalize_embeddings=True, convert_to_numpy=True))
        print(f"{min(i + a.bs, len(paths))}/{len(paths)}")
    np.savez("index.npz", embs=np.vstack(embs).astype("float32"), paths=np.array(paths), model=a.model)
    print("saved index.npz")


if __name__ == "__main__":
    main()
