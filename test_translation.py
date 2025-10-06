import requests
from transformers import pipeline

# --- 1. Setup ---
# Your live API URL from ngrok
api_url = "https://2253bdcb6201.ngrok-free.app/get_answer" 

# Initialize the Hugging Face translation pipelines
# This will download the models the first time you run it.
try:
    print("Loading translation models...")
    lang_to_en_translator = pipeline("translation", model="Helsinki-NLP/opus-mt-hi-en")
    en_to_lang_translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-hi")
    print("✅ Translation models loaded.")
except Exception as e:
    print(f"Error loading translation models: {e}")
    exit()

# --- 2. The User's Question ---
# A sample question in Hindi
original_question = "खसरे के टीके के सामान्य दुष्प्रभाव क्या हैं?" 
print(f"\nOriginal Question (Hindi): {original_question}")


# --- 3. Translate to English ---
print("\nTranslating to English...")
translated_result = lang_to_en_translator(original_question)
english_question = translated_result[0]['translation_text']
print(f"Translated Question (English): {english_question}")


# --- 4. Call Your AI API ---
print("\nCalling the AI API...")
try:
    response = requests.post(api_url, json={"question": english_question})
    response.raise_for_status() 
    english_answer = response.json().get("answer", "Sorry, I could not get an answer.")
    print(f"Received Answer (English): {english_answer}")
except requests.exceptions.RequestException as e:
    print(f"Error calling API: {e}")
    english_answer = "Could not connect to the AI service."


# --- 5. Translate Back to the Original Language ---
if "Could not connect" not in english_answer:
    print("\nTranslating back to Hindi...")
    translated_result = en_to_lang_translator(english_answer)
    final_answer = translated_result[0]['translation_text']
    print(f"Final Answer (Hindi): {final_answer}")
else:
    final_answer = english_answer # Don't translate the error message
    print(f"\nFinal Answer (Hindi): {final_answer}")