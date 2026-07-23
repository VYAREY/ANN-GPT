import torch
from tokenizers import Tokenizer, decoders
from model import GPT

BLOCK_SIZE = 512
EMBED_DIM = 512
N_HEADS = 8
N_LAYERS = 8

tok = Tokenizer.from_file("tokenizer.json")
tok.decoder = decoders.ByteLevel()

model = GPT(
    vocab_size=tok.get_vocab_size(),
    embed_dim=EMBED_DIM,
    block_size=BLOCK_SIZE,
    n_heads=N_HEADS,
    n_layers=N_LAYERS
)

state_dict = torch.load("saves/model_best.pth", map_location="cpu")
fixed_state_dict = {k.replace("._orig_mod.", "."): v for k, v in state_dict.items()}

model.load_state_dict(fixed_state_dict)
model.eval()

def apply_repetition_penalty(logits, generated_ids, penalty=1.3):
    for token_id in set(generated_ids):
        if logits[token_id] > 0:
            logits[token_id] /= penalty
        else:
            logits[token_id] *= penalty
    return logits

def generate(prompt, max_new_tokens=50, temperature=1.0, top_p=0.9):
    formatted = f"<user> {prompt} <assistant>"
    ids = tok.encode(formatted).ids
    prompt_len = len(ids)

    for _ in range(max_new_tokens):
        input_ids = torch.tensor([ids[-BLOCK_SIZE:]])
        logits = model(input_ids)
        next_logits = logits[0, -1, :].clone()
        next_logits = apply_repetition_penalty(next_logits, ids[prompt_len:], penalty=1.3)
        next_logits = top_p_filter(next_logits, top_p=top_p)
        probs = torch.softmax(next_logits / temperature, dim=-1)
        next_id = torch.multinomial(probs, 1).item()
        ids.append(next_id)

    return tok.decode(ids[prompt_len:])

def top_p_filter(logits, top_p=0.9):
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)
    
    mask = cum_probs > top_p
    mask[1:] = mask[:-1].clone()
    mask[0] = False
    
    sorted_logits[mask] = float('-inf')
    logits_filtered = torch.full_like(logits, float('-inf'))
    logits_filtered[sorted_idx] = sorted_logits
    return logits_filtered



while True:
    prompt = input("\n> ")
    if prompt == "exit":
        break
    print(generate(prompt, max_new_tokens=50, temperature=0.8))