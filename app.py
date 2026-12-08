"""Streamlit UI: search images by text or by a similar image."""
import numpy as np
import streamlit as st
from PIL import Image
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Semantic Image Search", page_icon="🔎", layout="wide")


@st.cache_resource
def load():
    idx = np.load("index.npz")
    return SentenceTransformer(str(idx["model"])), idx["embs"], idx["paths"]


model, embs, paths = load()
st.title("🔎 Semantic Image Search")
st.caption(f"{len(paths)} images indexed · CLIP zero-shot retrieval")

c1, c2 = st.columns([3, 1])
query = c1.text_input("Describe what you are looking for", "a dog playing on the beach")
k = c2.slider("Results", 4, 32, 12)
ref = st.file_uploader("...or search by a similar image", type=["jpg", "jpeg", "png", "webp"])

q = model.encode(Image.open(ref).convert("RGB") if ref else query, normalize_embeddings=True)
scores = embs @ q
top = np.argsort(-scores)[:k]
cols = st.columns(4)
for i, j in enumerate(top):
    cols[i % 4].image(str(paths[j]), caption=f"{scores[j]:.3f}", use_container_width=True)
