<h1 align="center">🔎 Semantic Image Search (CLIP)</h1>
<p align="center">
  <img src="https://img.shields.io/badge/CLIP-multimodal-412991?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Sentence--Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">Find photos by <b>meaning</b>, not filenames: type <i>"sunset over mountains"</i> or upload a similar picture.</p>

## 🧠 How it works
CLIP maps **images and text into the same vector space**. Every image is embedded once; a query is embedded at search time and ranked by cosine similarity — zero-shot, no training needed.

```
images ─▶ CLIP image encoder ─▶ index.npz
query  ─▶ CLIP text/image encoder ─▶ cosine similarity ─▶ top-k
```

## 🚀 Usage
```bash
pip install -r requirements.txt
python index.py ~/Pictures          # build the index once
streamlit run app.py
```
Tip: `--model clip-ViT-L-14` for higher quality.

## 📄 License
MIT © Sherzodjon Jorayev
