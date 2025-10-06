%%writefile main.py

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import gradio as gr # Import Gradio

# --- SETUP: Load All Models and Retriever Components ---
print("Loading all components... This may take a few minutes.")
try:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model_id = "BioMistral/BioMistral-7B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quantization_config, device_map='auto')
    embedding_model = SentenceTransformer('NeuML/pubmedbert-base-embeddings', device=device)
    index = faiss.read_index("faiss_index.idx")
    with open("text_chunks.pkl", "rb") as f:
        text_chunks = pickle.load(f)
    print("✅ All components loaded successfully!")
except Exception as e:
    print(f"An error occurred during model loading: {e}")
    
# --- The RAG Pipeline Function ---
def get_answer(user_question):
    """The complete RAG pipeline function."""
    # RETRIEVAL
    question_embedding = embedding_model.encode([user_question])
    k = 3
    distances, indices = index.search(np.array(question_embedding), k)
    retrieved_context = "\n\n".join([text_chunks[i] for i in indices[0]])

    # GENERATION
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

# --- Create and Launch the Gradio Interface ---
iface = gr.Interface(
    fn=get_answer,
    inputs=gr.Textbox(lines=2, placeholder="Ask a medical question..."),
    outputs="text",
    title="AI Health Chatbot",
    description="This is a demo of the RAG-based AI Health Chatbot. Enter a question to get an answer from the knowledge base."
)

# Launch the interface with a shareable public link
iface.launch(share=True)