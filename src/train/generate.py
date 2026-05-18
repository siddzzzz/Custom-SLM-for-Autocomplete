import os
import sys
# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch
import tiktoken
from src.model.config import SLMConfig
from src.model.transformer import SLM

def generate_text(prompt, num_samples=1, max_new_tokens=100, temperature=0.8, top_k=200, device='cuda'):
    """
    Generates text using the trained model.
    """
    # Load model
    ckpt_path = os.path.join('checkpoints', 'ckpt.pt')
    if not os.path.exists(ckpt_path):
        print("No checkpoint found! Train the model first.")
        return
        
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_args = checkpoint['model_args']
    config = SLMConfig(**model_args)
    model = SLM(config)
    state_dict = checkpoint['model']
    
    # Fix keys if needed
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    
    # Tokenizer
    enc = tiktoken.get_encoding("gpt2")
    start_ids = enc.encode(prompt)
    x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

    # Run generation
    with torch.no_grad():
        for k in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            print(f"--- Sample {k+1} ---")
            print(enc.decode(y[0].tolist()))
            print("---------------")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="The future of AI is", help="Input prompt")
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    generate_text(args.prompt, device=device)
