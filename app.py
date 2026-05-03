
import streamlit as st
import torch
from PIL import Image
from pathlib import Path
from transformers import CLIPProcessor, CLIPModel

EMBEDDINGS_FILE = "pokemon_embeddings.pt"
REFERENCE_DIR = Path("pokemon_jpg")
MODEL_NAME = "openai/clip-vit-base-patch32"
TOP_K = 3

st.set_page_config(
    page_title="Pokemon Identifier",
    page_icon="https://upload.wikimedia.org/wikipedia/commons/thumb/5/51/Pokebola-pokeball-png-0.png/960px-Pokebola-pokeball-png-0.png",
    layout="centered",
)

@st.cache_resource
def load_everything():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    data = torch.load(EMBEDDINGS_FILE, weights_only=False)
    return model, processor, device, data["embeddings"], data["names"]

model, processor, device, reference_embeddings, pokemon_names = load_everything()

def sort_key(p):
    return (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem)

image_paths_sorted = sorted(REFERENCE_DIR.glob("*.jpg"), key=sort_key)
name_to_image_path = dict(zip(pokemon_names, image_paths_sorted))

@torch.no_grad()
def predict_topk(image, k=3):
    if image.mode != "RGB":
        image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    outputs = model.get_image_features(**inputs)
    if isinstance(outputs, torch.Tensor):
        query = outputs
    elif getattr(outputs, "image_embeds", None) is not None:
        query = outputs.image_embeds
    elif getattr(outputs, "pooler_output", None) is not None:
        query = outputs.pooler_output
    else:
        query = outputs.last_hidden_state[:, 0, :]
    query = query / query.norm(dim=-1, keepdim=True)
    sims = (query.cpu() @ reference_embeddings.T).squeeze(0)
    top = sims.topk(k)
    return [(pokemon_names[i], float(s)) for s, i in zip(top.values, top.indices)]

st.title("🔍 Pokemon Identifier")
st.caption(f"Drop an image and I'll guess which of {len(pokemon_names)} Pokemon it is.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded)
    col_q, col_r = st.columns([1, 2])
    with col_q:
        st.markdown("**Your image**")
        st.image(image, use_container_width=True)
    with col_r:
        st.markdown("**Top 3 guesses**")
        with st.spinner("Thinking..."):
            results = predict_topk(image, k=TOP_K)
        for rank, (name, score) in enumerate(results, start=1):
            cols = st.columns([1, 3])
            with cols[0]:
                ref_path = name_to_image_path.get(name)
                if ref_path and ref_path.exists():
                    st.image(str(ref_path), width=100)
                else:
                    st.markdown("🔴")
            with cols[1]:
                st.markdown(f"**{rank}. {name.replace('-', ' ').title()}**")
                st.progress(min(max(score, 0.0), 1.0))
                st.caption(f"Similarity: {score:.3f}")

        top_name, top_score = results[0]
        display_name = top_name.replace('-', ' ').title()

        if top_score < 0.7:
            st.info("Top score below 0.70. Model is unsure. This might not be a Pokemon, or it might be an unusual one.")
        elif top_score >= 0.90:
            st.success(f"That has to be **{display_name}**, I'm sure it is!")
        elif top_score >= 0.80:
            st.success(f"This looks a lot like **{display_name}**. They might be cousins, who knows?")
else:
    st.info("Upload an image above to get started.")
