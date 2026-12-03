# Lab 3: Developing a Tiny Transformer Language Model

**Module:** PUSL 3205 - Large Language Models and Generative AI
**Name / Student ID:** [Add here]

## Objective
Build and train a small Transformer that predicts the next character and generates short stories.

## Dataset
`roneneldan/TinyStories` from Hugging Face. A subset of 5,000 stories is used.

## Setup
```bash
pip install torch datasets matplotlib
python tiny_transformer.py
```
A GPU is recommended. On a CPU, reduce `STEPS`.

## Code (`tiny_transformer.py`)
```python
import math, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from datasets import load_dataset

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
BLOCK, BATCH, DIM, HEADS, LAYERS, STEPS = 128, 64, 128, 4, 4, 3000

# 1. Load and explore
stories = load_dataset("roneneldan/TinyStories", split="train[:5000]")["text"]
for s in stories[:3]:
    print(s, "\nLength:", len(s), "\n")
print("Average length:", sum(map(len, stories)) / len(stories))

# 2. Character-level tokenizer
text = "\n".join(stories)
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda ids: "".join(chars[i] for i in ids)

# 3. Input and target sequences
data = torch.tensor(encode(text))
n = int(0.9 * len(data))
splits = {"train": data[:n], "val": data[n:]}
def batch(name):
    d = splits[name]
    ix = torch.randint(len(d) - BLOCK - 1, (BATCH,))
    x = torch.stack([d[i:i+BLOCK] for i in ix])
    y = torch.stack([d[i+1:i+BLOCK+1] for i in ix])
    return x.to(device), y.to(device)

# 4. Transformer
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.attn = nn.MultiheadAttention(DIM, HEADS, dropout=0.1, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(DIM, 4*DIM), nn.GELU(),
                                nn.Linear(4*DIM, DIM), nn.Dropout(0.1))
    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(len(chars), DIM)
        self.pos = nn.Embedding(BLOCK, DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.ln = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, len(chars))
    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.size(1), device=x.device))
        return self.head(self.ln(self.blocks(h)))

# 5. Initialise
model = TinyGPT().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
def loss_on(name):
    x, y = batch(name)
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

@torch.no_grad()
def evaluate(name):
    model.eval()
    v = sum(loss_on(name).item() for _ in range(20)) / 20
    model.train()
    return v

# 6-7. Train and monitor
history = []
for step in range(STEPS + 1):
    if step % 250 == 0:
        history.append((step, evaluate("train"), evaluate("val")))
        print(history[-1])
    loss = loss_on("train")
    opt.zero_grad(); loss.backward(); opt.step()

steps, tr, va = zip(*history)
plt.plot(steps, tr, label="train"); plt.plot(steps, va, label="validation")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.savefig("loss.png")

# 8. Evaluate
v = evaluate("val")
print("Validation loss:", v, "Perplexity:", math.exp(v))

# 9. Generate
@torch.no_grad()
def generate(prompt, length=400, temp=0.8):
    model.eval()
    ids = torch.tensor([encode(prompt)], device=device)
    for _ in range(length):
        p = F.softmax(model(ids[:, -BLOCK:])[:, -1] / temp, dim=-1)
        ids = torch.cat([ids, torch.multinomial(p, 1)], 1)
    return decode(ids[0].tolist())
print(generate("Once upon a time"))

# 11. Save
torch.save({"model": model.state_dict(), "chars": chars,
            "config": dict(block=BLOCK, dim=DIM, heads=HEADS, layers=LAYERS)},
           "tiny_transformer.pt")
```

## Experiments
Change one setting at a time and record the results.

| Run | Layers | Heads | Steps | Validation loss | Perplexity | Story quality |
|---|---|---|---|---|---|---|
| Baseline | 4 | 4 | 3000 | [Add] | [Add] | [Add] |
| More layers | 6 | 4 | 3000 | [Add] | [Add] | [Add] |
| More heads | 4 | 8 | 3000 | [Add] | [Add] | [Add] |
| More training | 4 | 4 | 6000 | [Add] | [Add] | [Add] |

## Mechanisms That Improve Performance
- **Self-attention:** lets each position use earlier context.
- **Multiple heads:** learn different relationships in parallel.
- **Residual connections and layer normalization:** make training more stable.
- **Dropout:** reduces overfitting.
- **AdamW:** updates parameters with adaptive steps and weight decay.

## Limitations
A character-level model trained on a small subset may produce repetitive or meaningless text.

## Optional
A chat window can be added with Gradio by calling `generate`.
