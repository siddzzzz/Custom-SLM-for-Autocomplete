from dataclasses import dataclass

@dataclass
class SLMConfig:
    block_size: int = 256 # Context length
    vocab_size: int = 50257 # GPT-2 vocab size
    n_layer: int = 6 # Increased to 6
    n_head: int = 6 # Increased to 6
    n_embd: int = 384 # Increased to 384
    dropout: float = 0.2 # Reduced dropout for larger model
    bias: bool = False # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
