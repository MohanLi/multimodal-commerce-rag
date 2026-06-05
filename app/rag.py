"""Phase 5 RAG pipeline — importable by the Phase 6 Streamlit UI.

Expects these files in a `data_dir`:
    embeddings_meta.csv
    text_embeddings.npy
    image_embeddings.npy
    faiss_text.index
    faiss_image.index
And images at  data_dir/images/{product_idx:05d}.jpg
"""
import os
import numpy as np
import pandas as pd
import faiss
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
from groq import Groq
from prompts import build_prompt, DEFAULT_SYSTEM_PROMPT

CLIP_ID = "openai/clip-vit-base-patch32"
DEFAULT_LLM = "llama-3.3-70b-versatile"

class MultimodalRAG:
    def __init__(self, data_dir: str, llm_model: str = DEFAULT_LLM, device: str = None):
        self.data_dir = data_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.meta = pd.read_csv(os.path.join(data_dir, "embeddings_meta.csv"))
        self.text_emb = np.load(os.path.join(data_dir, "text_embeddings.npy"))
        self.img_emb  = np.load(os.path.join(data_dir, "image_embeddings.npy"))
        self.text_index  = faiss.read_index(os.path.join(data_dir, "faiss_text.index"))
        self.image_index = faiss.read_index(os.path.join(data_dir, "faiss_image.index"))
        self.clip = CLIPModel.from_pretrained(CLIP_ID).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.tok  = CLIPTokenizer.from_pretrained(CLIP_ID)
        self.llm = Groq()
        self.llm_model = llm_model

    def image_path(self, row: int) -> str:
        return os.path.join(self.data_dir, "images", f"{int(self.meta.iloc[row]['product_idx']):05d}.jpg")

    def encode_text(self, t: str) -> np.ndarray:
        with torch.no_grad():
            e = self.tok(t, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            v = self.clip.get_text_features(**e)
            v = v / v.norm(dim=-1, keepdim=True)
            return v.cpu().numpy().astype(np.float32)[0]

    def encode_image(self, image) -> np.ndarray:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        with torch.no_grad():
            p = self.proc(images=image, return_tensors="pt").to(self.device)
            v = self.clip.get_image_features(**p)
            v = v / v.norm(dim=-1, keepdim=True)
            return v.cpu().numpy().astype(np.float32)[0]

    def retrieve(self, query_text: str = None, query_image=None, k: int = 5,
                 w_text: float = 0.5, w_image: float = 0.5):
        cand = {}
        if query_text and query_image is None:
            qv = self.encode_text(query_text)
            for ids_, sims_, w in [(self.text_index.search(np.atleast_2d(qv), k*2)[1][0],
                                    self.text_index.search(np.atleast_2d(qv), k*2)[0][0], w_text),
                                   (self.image_index.search(np.atleast_2d(qv), k*2)[1][0],
                                    self.image_index.search(np.atleast_2d(qv), k*2)[0][0], w_image)]:
                for i, s in zip(ids_, sims_):
                    cand[int(i)] = max(cand.get(int(i), -1), float(s) * w)
        elif query_image is not None and not query_text:
            qv = self.encode_image(query_image)
            sims_, ids_ = self.image_index.search(np.atleast_2d(qv), k*2)
            for i, s in zip(ids_[0], sims_[0]):
                cand[int(i)] = float(s)
        else:
            qt = self.encode_text(query_text); qi = self.encode_image(query_image)
            for qv, w in [(qt, w_text), (qi, w_image)]:
                sims_, ids_ = self.image_index.search(np.atleast_2d(qv), k*2)
                for i, s in zip(ids_[0], sims_[0]):
                    cand[int(i)] = cand.get(int(i), 0) + float(s) * w
        return sorted(cand.items(), key=lambda x: -x[1])[:k]

    def build_context_block(self, retrieved, max_chars_each: int = 1200) -> str:
        blocks = []
        for rank, (row, score) in enumerate(retrieved, 1):
            ctx = str(self.meta.iloc[row]["generation_context"])[:max_chars_each]
            blocks.append(f"--- PRODUCT {rank} (similarity {score:.3f}) ---\n{ctx}")
        return "\n\n".join(blocks)

    def answer(self, query_text: str = None, query_image=None,
               k: int = 5, strategy: str = "few_shot",
               temperature: float = 0.2, max_tokens: int = 400):
        retrieved = self.retrieve(query_text=query_text, query_image=query_image, k=k)
        ctx = self.build_context_block(retrieved)
        user_msg = query_text or "The user uploaded an image. Identify the product and briefly describe it."
        if query_image is not None and query_text:
            user_msg = f"[The user uploaded an image; the retrieved products are the closest visual matches.] {query_text}"
        messages = build_prompt(user_msg, ctx, strategy=strategy)
        resp = self.llm.chat.completions.create(
            model=self.llm_model, messages=messages,
            temperature=temperature, max_tokens=max_tokens,
        )
        return {"answer": resp.choices[0].message.content.strip(),
                "retrieved": retrieved, "messages": messages}
