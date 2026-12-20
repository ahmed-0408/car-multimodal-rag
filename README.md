# Car Multimodal RAG

A small, fully local multimodal RAG app for car images.

- **Retrieval:** images are embedded with CLIP (`clip-ViT-B-32`, sentence-transformers) and stored in a ChromaDB collection (cosine similarity).
- **Generation:** a text query retrieves the 3 closest images, which are sent with the question to **LLaVA** running in Ollama.
- **UI:** Streamlit, with two tabs: *Indexation* and *Recherche*.

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) with the LLaVA model:

```bash
ollama pull llava
```

## Run

```bash
uv sync
uv run streamlit run main.py
```

1. Open the **Indexation** tab and click **Lancer l'indexation** (embeds everything in `images/` into `chroma_image_db/`).
2. Open the **Recherche** tab and type a query, e.g. `a red sports car`.

To use your own dataset, put `.jpg`, `.jpeg`, `.png` or `.webp` files in `images/` and re-run the indexation.

## Project structure

```
main.py        # Streamlit app: CLIP embeddings, ChromaDB indexing/search, LLaVA answer
images/        # sample car images
pyproject.toml # dependencies (uv)
```
