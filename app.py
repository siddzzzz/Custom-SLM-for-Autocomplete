# app.py

import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM

## --- 1. MODEL LOADING AND CACHING ---
# Use Streamlit's cache_resource decorator to load the model and tokenizer 
# only once when the app starts, which dramatically speeds up subsequent interactions.
@st.cache_resource
def load_model():
    # Using a small, fast model for demonstration
    model_name = "gpt2" 
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        return tokenizer, model
    except Exception as e:
        st.error(f"Failed to load model '{model_name}'. Please ensure you have an internet connection and the model name is correct.")
        st.stop()
    
# Load the model and tokenizer globally
tokenizer, model = load_model()

## --- 2. AUTOGENERATION FUNCTION DEFINITION ---
def generate_autocomplete_suggestions(prompt: str, num_suggestions: int = 3, max_length: int = 15) -> list:
    """
    Generates potential next phrases/words based on the input prompt using the pre-trained model.
    """
    if not prompt.strip():
        return []

    # Encode the input prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    
    # Generate text sequences
    outputs = model.generate(
        input_ids,
        max_length=input_ids.shape[-1] + max_length, 
        num_return_sequences=num_suggestions, 
        do_sample=True, # Enable sampling for varied suggestions
        top_k=50, 
        top_p=0.95,
        temperature=0.7, # Moderate temperature for focused but diverse text
        pad_token_id=tokenizer.eos_token_id 
    )

    suggestions = []
    # Decode and process the outputs
    for output in outputs:
        full_text = tokenizer.decode(output, skip_special_tokens=True)
        
        # Isolate the suggested part
        if full_text.startswith(prompt):
            # The suggestion is the rest of the text
            suggestion_suffix = full_text[len(prompt):].strip()
            # Split and join to get only the next few words (e.g., 5 words)
            next_words = " ".join(suggestion_suffix.split()[:5]) 
            
            # Combine the original prompt and the suggestion for a complete phrase
            suggestions.append(prompt + " " + next_words)
        else:
            # Fallback if the decoding is strange
            suggestions.append(full_text)
            
    # Remove duplicates and return the clean suggestions
    return list(dict.fromkeys(suggestions))

## --- 3. STREAMLIT UI CODE ---

st.set_page_config(page_title="AI Autocomplete Demo", layout="centered")
st.title("💡 AI Autocomplete Demo (GPT-2)")
st.caption("Enter a phrase and get AI-powered next-phrase suggestions.")

# Text area for user input
user_input = st.text_area(
    "**Start Typing Here:**",
    placeholder="e.g., The secret to a good life is",
    height=100
)

# Slider for suggestion quantity
num_suggestions = st.slider(
    "Number of Suggestions to Generate", 
    min_value=1, 
    max_value=5, 
    value=3
)

# Button to trigger the generation
if st.button("✨ Get Suggestions"):
    if user_input:
        # Use a spinner while the model is thinking
        with st.spinner('Thinking... Generating suggestions from GPT-2...'):
            try:
                # Call the defined function
                suggestions = generate_autocomplete_suggestions(
                    prompt=user_input, 
                    num_suggestions=num_suggestions
                )
                
                st.subheader(f"✅ Top {len(suggestions)} Predictions:")
                
                # Display results
                for i, suggestion in enumerate(suggestions):
                    # Find the portion that was suggested (text after the input)
                    suggested_text = suggestion[len(user_input):].strip()
                    
                    # Display the input bolded and the suggestion italicized
                    display_text = f"**{user_input}** *{suggested_text}*"
                    st.markdown(f"**{i+1}.** {display_text}")

            except Exception as e:
                st.error(f"An error occurred during generation: {e}")
    else:
        st.warning("Please enter some text in the box above to get suggestions.")