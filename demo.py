import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- Step 1: Load the Model and Tokenizer (Once) ---
# This part runs only once when you start the script.
model_id = "BioMistral/BioMistral-7B"

print("Loading model and tokenizer... Please wait.")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    print("✅ Model loaded successfully! You can now start chatting.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please make sure you have a stable internet connection for the first download.")
    exit()

# --- Step 2: Define a Placeholder Context ---
# In your final project, this context will be dynamically retrieved
# based on the user's query. For now, we'll use a fixed context
# to simulate the RAG (Retrieval-Augmented Generation) process.
retrieved_context = """
Preventive healthcare focuses on maintaining health and preventing illness before it starts.
Key practices include regular check-ups, a balanced diet, consistent physical activity,
and getting timely vaccinations. The MMR vaccine protects against measles, mumps, and rubella.
Common side effects of the MMR vaccine are mild, such as fever or a sore arm. A balanced
diet should include fruits, vegetables, lean proteins, and whole grains, while limiting
processed foods, sugar, and saturated fats.
"""

# --- Step 3: Create the Interactive Loop ---
def run_chat():
    print("--- AI Health Assistant ---")
    print("Type your health question below. Type 'quit' or 'exit' to end the chat.")
    print("-" * 30)

    while True:
        # Get user input from the terminal
        user_question = input("You: ")

        # Check if the user wants to exit
        if user_question.lower() in ["quit", "exit"]:
            print("AI Assistant: Goodbye! Stay healthy.")
            break

        # Create the prompt for the model
        prompt = f"""
        Based on the provided context, answer the user's question clearly and simply.

        Context:
        {retrieved_context}

        Question:
        {user_question}

        Answer:
        """

        # Generate the response
        try:
            # Tokenize the prompt
            inputs = tokenizer(prompt, return_tensors="pt")

            # Generate new tokens
            outputs = model.generate(**inputs, max_new_tokens=200)

            # Decode the output
            answer_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Clean up the output to show only the answer
            final_answer = answer_text.split("Answer:")[1].strip()
            
            print(f"AI: {final_answer}")

        except Exception as e:
            print(f"An error occurred during generation: {e}")

        print("-" * 30)

# Start the chat session
if __name__ == "__main__":
    run_chat()