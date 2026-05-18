import os
import sys
# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch
import tiktoken
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from src.model.config import SLMConfig
from src.model.transformer import SLM

app = FastAPI()

# Mount static files if needed (e.g. css/js)
# app.mount("/static", StaticFiles(directory="src/ui/static"), name="static")

templates = Jinja2Templates(directory="src/ui/templates")

# Global model and tokenizer
model = None
enc = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_model():
    global model, enc
    ckpt_path = os.path.join('checkpoints', 'ckpt.pt')
    if not os.path.exists(ckpt_path):
        print("Checkpoint not found. Model will not be loaded.")
        return

    print(f"Loading model from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_args = checkpoint['model_args']
    config = SLMConfig(**model_args)
    model = SLM(config)
    
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    
    enc = tiktoken.get_encoding("gpt2")
    print("Model loaded successfully.")

@app.on_event("startup")
async def startup_event():
    load_model()

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

class CompletionRequest(BaseModel):
    text: str
    max_new_tokens: int = 10
    temperature: float = 0.8

@app.post("/predict")
async def predict(req: CompletionRequest):
    global model, enc
    if model is None:
        return JSONResponse(content={"error": "Model not loaded. Train the model first."}, status_code=503)
    
    if not req.text:
        return {"completion": ""}

    start_ids = enc.encode(req.text)
    x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

    with torch.no_grad():
        # Generate a few tokens
        y = model.generate(x, req.max_new_tokens, temperature=req.temperature, top_k=50)
        
        # Decode only the new tokens
        generated_ids = y[0].tolist()[len(start_ids):]
        completion = enc.decode(generated_ids)
        
    return {"completion": completion}
