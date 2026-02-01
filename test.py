# Install dependencies (run this first in a separate cell)

!pip install transformers
!pip install faiss-cpu  
!pip install scikit-learn
!pip install matplotlib
!pip install seaborn
!pip install pillow


import time
import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel
import faiss
from PIL import Image

# --- Setup ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Primjer slike (zamijeni s vlastitom)
image_path = "/content/sample.jpg"
image = Image.open(image_path).convert("RGB")

# --- FAISS placeholder ---
# Simuliramo poznate face embeddings
dimension = 512  # CLIP ViT-B/32 embedding size
known_face_encodings = np.random.randn(10, dimension).astype("float32")  # 10 random "faces"
faiss_index = faiss.IndexFlatL2(dimension)
faiss_index.add(known_face_encodings)

# --- Inference timing ---
n_runs = 50
embedding_times = []
faiss_times = []

for _ in range(n_runs):
    # --- Embedding extraction ---
    start = time.time()
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
    embedding = outputs.cpu().numpy().flatten()
    embedding /= np.linalg.norm(embedding)  # Normalize
    end = time.time()
    embedding_times.append((end - start) * 1000)  # ms

    # --- FAISS search ---
    start = time.time()
    D, I = faiss_index.search(embedding[np.newaxis, :], k=5)  # top-5 neighbors
    end = time.time()
    faiss_times.append((end - start) * 1000)  # ms

# --- Results ---
print(f"Average embedding extraction time: {np.mean(embedding_times):.2f} ms")
print(f"Average FAISS search time: {np.mean(faiss_times):.2f} ms")
print(f"Total average inference (embedding + FAISS): {np.mean(embedding_times) + np.mean(faiss_times):.2f} ms")

# --- Optional: print nearest neighbor indices ---
print("Top-5 nearest neighbors indices:", I[0])
print("Distances:", D[0])

