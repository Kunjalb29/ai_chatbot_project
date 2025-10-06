# Import the necessary classes from the transformers library
from transformers import AutoTokenizer, AutoModelForCausalLM

# Define the unique identifier for the BioMistral model on Hugging Face
model_id = "BioMistral/BioMistral-7B"

print(f"Starting download for model: {model_id}")

# --- Download the Tokenizer ---
# The tokenizer prepares text so the model can understand it.
# The .from_pretrained() function handles the download and caching.
print("Downloading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
print("Tokenizer downloaded successfully!")


# --- Download the Model ---
# This is the main download for the model's weights.
# WARNING: This is a large download (~14 GB) and may take a while
# depending on your internet connection.
print("Downloading model... (This may take a long time)")
model = AutoModelForCausalLM.from_pretrained(model_id)
print("✅ Model downloaded successfully!")

# You can add a final message to confirm completion
print("\nProcess finished. BioMistral is now available in your Hugging Face cache.")

