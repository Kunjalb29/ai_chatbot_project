import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import textwrap

# --- SETUP: Load All Models and Retriever Components ---
print("Loading all components... This may take a few minutes.")

# Set device to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 1. Load BioMistral for generation with 4-bit quantization
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)
model_id = "BioMistral/BioMistral-7B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map=device
)

# 2. Load PubMedBERT for retrieval
embedding_model = SentenceTransformer('NeuML/pubmedbert-base-embeddings', device=device)

# 3. Load the FAISS index and text chunks
index = faiss.read_index("faiss_index.idx")
with open("text_chunks.pkl", "rb") as f:
    text_chunks = pickle.load(f)

print("✅ All components loaded successfully!")

def get_answer(user_question):
    """The complete RAG pipeline function."""
    # --- RETRIEVAL PHASE ---
    question_embedding = embedding_model.encode([user_question])
    k = 3
    distances, indices = index.search(np.array(question_embedding), k)
    retrieved_context = "\n\n".join([text_chunks[i] for i in indices[0]])

    # --- GENERATION PHASE ---
    prompt = f"""
Use the following context to provide a clear and concise answer to the question.

Context:
{retrieved_context}

Question:
{user_question}

Answer:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(**inputs, max_new_tokens=256, pad_token_id=tokenizer.eos_token_id)
    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    final_answer = decoded_output.split("Answer:")[1].strip()

    return final_answer

# --- Interactive Chat Loop ---
if __name__ == "__main__":
    print("\n--- AI Health Assistant ---")
    print("Your knowledge base is ready. Ask any question related to your documents.")
    while True:
        query = input("\nAsk a medical question (or type 'quit' to exit): ")
        if query.lower() == 'quit':
            break
        
        answer = get_answer(query)
        # Format the output for better readability
        wrapped_text = textwrap.fill(answer, width=80)
        print("\n--- Answer ---\n", wrapped_text)