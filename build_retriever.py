import os
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import sys

# --- IMPORTANT: CONFIGURE YOUR CSV SETTINGS HERE ---
# Change this to the actual name of the column in your CSV that contains the text.
text_column_name = 'Disease' 
# For example, if your column is named 'symptoms' or 'description', change it to that.


# --- 1. Load and Process Documents from CSV Files ---
print("Loading documents from CSV files...")
documents = []
data_dir = 'data'

if not os.path.exists(data_dir):
    print(f"Error: The directory '{data_dir}' was not found.")
    sys.exit()

for file_name in os.listdir(data_dir):
    if file_name.endswith('.csv'):
        csv_path = os.path.join(data_dir, file_name)
        try:
            # Read the CSV file using pandas
            df = pd.read_csv(csv_path)
            
            # Check if the specified text column exists
            if text_column_name in df.columns:
                # Add the text from each row in the specified column to our documents list
                documents.extend(df[text_column_name].dropna().astype(str).tolist())
            else:
                print(f"Warning: Column '{text_column_name}' not found in {file_name}. Skipping this file.")

        except Exception as e:
            print(f"Error reading {file_name}: {e}")

# --- 2. Chunk the Documents ---
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
text_chunks = text_splitter.split_text("\n".join(documents)) # Join all text and then split
print(f"Created {len(text_chunks)} text chunks.")

if not text_chunks:
    print("\nError: No text chunks were created. Please check your 'data' folder and CSV files.")
    sys.exit()

# --- 3. Create Embeddings with PubMedBERT ---
print("Loading PubMedBERT model...")
embedding_model = SentenceTransformer('NeuML/pubmedbert-base-embeddings')

print("Creating embeddings for text chunks... (This may take a while)")
embeddings = embedding_model.encode(text_chunks, show_progress_bar=True)

# --- 4. Store in FAISS Vector Database ---
print("Creating and saving FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

faiss.write_index(index, "faiss_index.idx")
with open("text_chunks.pkl", "wb") as f:
    pickle.dump(text_chunks, f)

print("✅ Retriever build complete! Index and chunks are saved.")