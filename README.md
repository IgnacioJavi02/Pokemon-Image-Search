# Pokemon Image Search

Upload a Pokemon image and get the top 3 guesses. Built with CLIP. No training needed.

![Demo](<img width="772" height="733" alt="image" src="https://github.com/user-attachments/assets/1263cad0-3217-44b8-84d1-fb685cc43dd7" />
)

## This is how it works

Instead of training a classifier from the beginning, this project uses OpenAI's CLIP to compute a 512-dimensional embedding for each reference Pokemon image. New images are classified by finding the nearest embeddings by cosine similarity.

This means that:
- **No training required**: CLIP already understands visual concepts
- **Single reference image per class is enough**: the model generalizes from CLIP's pretraining
- **Top-3 predictions**: make visually similar Pokemon easier to disambiguate

## Limitations

- Real world photos score lower than official artwork
- The model can't say: not a Pokemon
- Pokemon with very similar designs sometimes appear in each others top 3

## Setup

1. Install dependencies:

       pip install -r requirements.txt

2. Run the app:

       streamlit run app.py

3. Open `http://localhost:8501` and upload any Pokemon image.

## Rebuilding the embeddings

The repo includes precomputed embeddings (`pokemon_embeddings.pt`). If you want to rebuild them yourself:

1. Download the [Pokemon Images Dataset from Kaggle](https://www.kaggle.com/datasets/kvpratama/pokemon-images-dataset)
2. Extract `pokemon_jpg/` into the project root
3. Run `build_embeddings.ipynb`

## Tech stack

- **CLIP** (`openai/clip-vit-base-patch32`) for image embeddings
- **PyTorch** for the model
- **Streamlit** for the web UI
- **Hugging Face Transformers** for model loading
