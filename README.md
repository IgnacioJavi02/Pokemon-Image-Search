# Pokemon Image Search

Upload a Pokemon image and get the top 3 guesses. Built with CLIP. No training needed.

## This is how it works

Instead of training a classifier from the beginning, this project uses OpenAI's CLIP to compute a 512-dimensional embedding for each reference Pokemon image. New images are classified by finding the nearest embeddings by cosine similarity.

This means that:
- **No training required**: CLIP already understands visual concepts
- **Single reference image per class is enough**: the model generalizes from CLIP's pretraining
- **Top-3 predictions**: make visually similar Pokemon easier to disambiguate
