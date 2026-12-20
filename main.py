import streamlit as st
import os
import base64
from PIL import Image
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(layout="wide", page_title="Recherche Images + LLaVA (Local)")

@st.cache_resource
def load_clip_model():
    return SentenceTransformer("clip-ViT-B-32")

@st.cache_resource
def load_llava():
    return ChatOllama(
        model="llava",
        temperature=0,
        num_ctx=8192,
        num_gpu=-1
    )

@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path="./chroma_image_db")
    return client.get_or_create_collection(
        name="vehicules",
        metadata={"hnsw:space": "cosine"}
    )

clip_model = load_clip_model()
llm = load_llava()
collection = get_chroma_collection()

# =========================================================
# EMBEDDINGS
# =========================================================
def embed_image(img: Image.Image):
    return clip_model.encode(img.convert("RGB"))

def embed_text(text: str):
    return clip_model.encode(text)

# =========================================================
# INDEXATION
# =========================================================
def index_images(folder_path="images"):
    if not os.path.exists(folder_path):
        st.error("Dossier images introuvable")
        return 0

    indexed = 0
    existing_ids = set(collection.get()["ids"])

    for filename in sorted(os.listdir(folder_path)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue

        # filename as id: stable when images are added or removed
        doc_id = filename
        if doc_id in existing_ids:
            continue

        try:
            path = os.path.join(folder_path, filename)
            img = Image.open(path)

            embedding = embed_image(img)

            collection.add(
                embeddings=[embedding],
                metadatas=[{"filename": filename, "path": path}],
                ids=[doc_id]
            )
            indexed += 1

        except Exception as e:
            st.warning(f"Erreur {filename}: {e}")

    return indexed

# =========================================================
# SEARCH
# =========================================================
def search_images(query, n_results=3):
    query_embedding = embed_text(query)

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["metadatas", "distances"]
    )

# =========================================================
# LLaVA
# =========================================================
def ask_llava(question, results):
    metas = results["metadatas"][0]

    content = [{"type": "text", "text": question}]

    st.subheader("🖼️ Images trouvées")

    for meta in metas:
        with open(meta["path"], "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

        st.image(f"data:image/jpeg;base64,{b64}", width=400)

        content.append({
            "type": "image_url",
            "image_url": f"data:image/jpeg;base64,{b64}"
        })

    message = HumanMessage(content=content)
    response = llm.invoke([message])

    return response.content

# =========================================================
# APP
# =========================================================
def main():
    st.title("🔍 Recherche d’Images + LLaVA (Local)")

    tab1, tab2 = st.tabs(["📦 Indexation", "🔎 Recherche"])

    # -------------------------
    # TAB 1: INDEXATION
    # -------------------------
    with tab1:
        st.subheader("Indexer les images")

        if st.button("🔄 Lancer l’indexation"):
            with st.spinner("Indexation en cours..."):
                count = index_images("images")
            st.success(f"{count} images indexées")

    # -------------------------
    # TAB 2: SEARCH
    # -------------------------
    with tab2:
        st.subheader("Recherche intelligente")

        query = st.text_input("Ta requête")

        if query and collection.count() == 0:
            st.warning("Aucune image indexée : lance d'abord l'indexation.")
        elif query:
            with st.spinner("Recherche..."):
                results = search_images(query)

            with st.spinner("Analyse LLaVA..."):
                answer = ask_llava(query, results)

            st.subheader("💬 Réponse")
            st.write(answer)

if __name__ == "__main__":
    main()