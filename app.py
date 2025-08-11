import os
import librosa
import openl3
import numpy as np
import faiss
import json
from tqdm import tqdm
from transformers import pipeline


AUDIO_DIR = "C:\\Users\\shrir\\OneDrive\\Documents\\project shazam\\mp3"
OUTPUT_DIR = "C:\\Users\\shrir\\OneDrive\\Documents\\project shazam\\mp3_vectors"
METADATA_FILE = "C:\\Users\\shrir\\OneDrive\\Documents\\project shazam\\metadata.json"
FILETYPE = ".mp3"
SAMPLING_RATE = 16000
EMBED_SIZE = 512
INPUT_REPR = "mel256"
K_COMP = 5

# Preload the OpenL3 model and LLM pipeline
model = openl3.models.load_audio_embedding_model(content_type="music", input_repr=INPUT_REPR, embedding_size=EMBED_SIZE)
llama_pipeline = pipeline("text-generation", model="microsoft/Phi-3-mini-4k-instruct", device=0, trust_remote_code=True)

# Load metadata
with open(METADATA_FILE, "r") as f:
    metadata = json.load(f) 

def extract_embedding(audio_path, sr=SAMPLING_RATE):
    audio, _ = librosa.load(audio_path, sr=sr, mono=True)
    embedding, _ = openl3.get_audio_embedding(audio, sr, model=model)
    return compress_embedding(embedding)

def compress_embedding(emb):
    mean_emb = np.mean(emb, axis=0)
    std_emb = np.std(emb, axis=0)
    max_emb = np.max(emb, axis=0)
    min_emb = np.min(emb, axis=0)
    return np.concatenate([mean_emb, std_emb, max_emb, min_emb])  # Returns (4 * embedding_dim,)


def vectorize_audio_files():
    for root, _, files in os.walk(AUDIO_DIR):
        for filename in tqdm(files):
            if filename.endswith(FILETYPE):
                audio_path = os.path.join(root, filename)
                embedding = extract_embedding(audio_path)

                # Preserve subdirectory structure in OUTPUT_DIR
                relative_path = os.path.relpath(audio_path, AUDIO_DIR)
                output_path = os.path.join(OUTPUT_DIR, relative_path.replace(FILETYPE, ".npy"))
                
                # Create directories if they don't exist
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                np.save(output_path, embedding)

# vectorize_audio_files()


embeddings = []
filenames = []

for root, _, files in os.walk(OUTPUT_DIR):
    for filename in files:
        if filename.endswith(".npy"):
            embedding = np.load(os.path.join(root, filename))
            embeddings.append(embedding)
            filenames.append(filename.replace(".npy", FILETYPE))

embeddings = np.array(embeddings).astype('float32')


d = embeddings.shape[1]
print("The vector size is", d)
index = faiss.IndexFlatL2(d)
index.add(embeddings)

print(f"Added {len(embeddings)} embeddings to the FAISS index.")


def query_audio(audio_path, index, filenames, sr=SAMPLING_RATE, embedding_size=EMBED_SIZE, top_k=K_COMP):
    query_embedding = extract_embedding(audio_path, sr).astype('float32')
    distances, indices = index.search(np.expand_dims(query_embedding, axis=0), top_k)
    
    results = [(filenames[idx], distances[0][i]) for i, idx in enumerate(indices[0])]

    print("The top k tracks are: ")
    for i in results:
        print("Track: ", i[0])
        print("----distance:", i[1])

    # Collect metadata for top-k tracks
    metadata_results = []
    for filename, distance in results:
        meta = metadata.get(filename, {})
        meta["filename"] = filename
        meta["distance"] = distance
        metadata_results.append(meta)
    
    # Construct prompt for LLM
    prompt = "You are an expert music recommendation assistant.\n"
    prompt += "The user queried a song, and you found the following similar tracks:\n\n"
    
    for meta in metadata_results:
        prompt += f"- **Title**: {meta.get('title', 'Unknown')}\n"
        prompt += f"  **Album**: {meta.get('album', 'Unknown')}\n"
        prompt += f"  **Duration**: {meta.get('duration', 'Unknown')} seconds\n"
        prompt += f"  **Distance**: {meta['distance']:.4f}\n\n"
    
    prompt += "Interpret the above results based on their distance and present the most likely tracks to the user based on the distance(smaller the distance the more likely it is)."
    
    output = llama_pipeline(prompt, 
                            max_length=512, 
                            num_return_sequences=1, 
                            truncation=True,
                            # do_sample=True,
                            # temperature=0.7
                            )[0]["generated_text"]
    
    return output

# Example query
query_path = r"C:\Users\shrir\OneDrive\Documents\project shazam\11453_515202_2.mp3"
output = query_audio(query_path, index, filenames)

print("Generated Recommendation:\n")
print(output)
