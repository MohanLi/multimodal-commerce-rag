# Multimodal E-commerce RAG

A vision-language conversational AI for e-commerce that answers product questions
from **both text and images**. It uses CLIP to embed ~10K Amazon products into a
shared image-text space, retrieves with FAISS, and generates grounded answers with
Llama-3.3-70B. Built for the *Generative AI Principles* course (Project 2 / Final).

---

## Highlights

- **Shared multimodal embedding space** via CLIP (`ViT-B/32`) — text queries can retrieve images, and image queries can retrieve text.
- **FAISS retrieval** over ~10K products, evaluated with strict Recall@K *and* category-level hit rate in both directions.
- **RAG generation** with Llama-3.3-70B (via Groq) and three prompting strategies (zero-shot, few-shot, multi-shot) compared head-to-head.
- **Handles five interaction modes** from the brief: product features, product comparison, image identification, image + how-to, and "show me a picture of X."
- **Team evaluation adapter** scored on a shared 113-question benchmark for cross-team comparison.
- **Streamlit demo** with text and image input, served over a public tunnel.

## Architecture

```
Amazon products (text + images)
        │
        ▼
   CLIP ViT-B/32 ──► text embeddings ──┐
                └──► image embeddings ──┤
                                        ▼
                              FAISS indexes (text / image)
                                        │
        text or image query ──► CLIP encode ──► top-K retrieval
                                        │
                          retrieved product context
                                        │
                          prompt (zero / few / multi-shot)
                                        │
                          Llama-3.3-70B (Groq) ──► grounded answer + product image
```

## Results

**CLIP retrieval** (strict Recall@K, with category-level hit rate):

| Direction      | R@1   | R@5   | R@10  | Category Hit@10 |
|----------------|:-----:|:-----:|:-----:|:---------------:|
| Text → Image   | 36.0% | 60.4% | 69.6% |      98.9%      |
| Image → Text   | 40.8% | 65.2% | 74.1% |      98.0%      |

Macro-average strict Recall@10: **0.711**.

**End-to-end system** (shared 113-question team benchmark):

| Metric                    | Score  |
|---------------------------|:------:|
| Recall@5                  | 84.9%  |
| Recall@1                  | 69.8%  |
| Image-retrieval accuracy  | 68.0%  |
| Fact recall               | 44.6%  |

## Repository structure

```
.
├── notebooks/
│   ├── 03_clip_embeddings_colab.ipynb   # CLIP encode text + images → embeddings
│   ├── 04_retrieval_eval_colab.ipynb    # FAISS indexes + Recall@K evaluation
│   ├── 05_rag_pipeline_colab_V0.ipynb   # LLM integration + prompt-strategy comparison
│   ├── 06_team_evaluation_colab.ipynb   # 113-question shared benchmark run
│   └── 07_phase6_streamlit_colab.ipynb  # launch the Streamlit demo via a tunnel
├── app/
│   ├── rag.py                           # MultimodalRAG class (retrieval + generation)
│   └── prompts.py                       # zero / few / multi-shot prompt templates
├── docs/
│   └── project-brief.pdf                # original course assignment
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

## Getting started

> Developed on **Google Colab** (a T4 GPU makes embedding generation fast; the rest
> runs fine on CPU). Run the notebooks in order — each phase writes artifacts the
> next one loads.

1. **Data**: download the [Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020) from Kaggle. The notebooks expect product images and a metadata table (see notebook 03 for the exact Drive layout).
2. **Install dependencies** (for local runs):
   ```bash
   pip install -r requirements.txt
   ```
3. **Add your key**: copy `.env.example` to `.env` and add a free [Groq](https://console.groq.com) API key.
4. **Run** `03 → 04 → 05 → 06`, then `07` for the demo.

### Reusing the pipeline in code

The `app/` modules are importable on their own:

```python
from app.rag import MultimodalRAG

rag = MultimodalRAG(data_dir="data")          # expects embeddings + FAISS indexes + images
answer = rag.answer("What are the features of the Echo Dot?", strategy="few_shot")
```

## Notes

- Large artifacts (the image set, `*.npy` embeddings, FAISS indexes) are **not** committed — they are produced by notebook 03/04 and stored in Drive at runtime. `app/rag.py` documents the exact files it expects in `data_dir`.
- The Streamlit `app.py` UI lives alongside `rag.py`/`prompts.py` in the runtime app folder; `rag.py` and `prompts.py` (extracted here) contain the core logic.
- No API keys are stored anywhere in this repository.

## License

Released under the [MIT License](LICENSE).
