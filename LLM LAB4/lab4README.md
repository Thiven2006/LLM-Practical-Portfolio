# Lab 4: Fine-Tuning an LLM using LoRA/QLoRA

**Module:** PUSL 3205 - Large Language Models and Generative AI
**Name / Student ID:** [Add here]

## Objective
Fine-tune a small instruction-tuned model on a computer shop domain and compare it with the original model.

## Model
`Qwen/Qwen2.5-0.5B-Instruct`

## Setup
```bash
pip install torch transformers datasets peft trl accelerate bitsandbytes
python finetune.py
```
Use a machine with an NVIDIA GPU or Google Colab. QLoRA (4-bit) needs the GPU.

## Dataset
Create `shop.csv` with the columns `question,answer` and at least 30 pairs about your shop. Example rows (fictional shop):

```csv
question,answer
"What are your opening hours?","We are open from 9 am to 7 pm, Monday to Saturday."
"Do you repair laptops?","Yes, we repair laptops. Diagnosis takes one to two days."
"What is the warranty on a new keyboard?","New keyboards have a six month warranty."
```

## Code (`finetune.py`)
```python
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# GPU check
assert torch.cuda.is_available(), "No GPU found"
gpu = torch.cuda.get_device_properties(0)
print(gpu.name, round(gpu.total_memory / 1e9, 1), "GB")

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb,
                                             device_map="auto")

tests = ["What are your opening hours?",          # in training data
         "Can you fix my broken laptop screen?",  # unseen
         "Are you open on Sunday?"]               # unseen

@torch.no_grad()
def ask(m, q):
    m.eval()
    x = tok.apply_chat_template([{"role": "user", "content": q}],
                                add_generation_prompt=True, return_tensors="pt",
                                return_dict=True).to(m.device)
    out = m.generate(**x, max_new_tokens=80, do_sample=False)
    return tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True)

before = [ask(model, q) for q in tests]

# Dataset
data = load_dataset("csv", data_files="shop.csv", split="train")
assert len(data) >= 30, "Add at least 30 pairs"
data = data.map(lambda r: {"messages": [
    {"role": "user", "content": r["question"]},
    {"role": "assistant", "content": r["answer"]}]},
    remove_columns=data.column_names)

# LoRA and training
model = prepare_model_for_kbit_training(model)
lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
args = SFTConfig(output_dir="out", num_train_epochs=5, per_device_train_batch_size=2,
                 learning_rate=2e-4, logging_steps=5, report_to="none",
                 fp16=False, bf16=False)
trainer = SFTTrainer(model=model, args=args, train_dataset=data,
                     peft_config=lora, processing_class=tok)
trainer.train()
trainer.save_model("shop-lora")

# Compare
trainer.model.config.use_cache = True
for q, b in zip(tests, before):
    print("\nQ:", q, "\nBefore:", b, "\nAfter:", ask(trainer.model, q))
```

## Records
**What GPU is available?** [Add name and memory]

**Why is a GPU useful for LLM fine-tuning?** Training needs a very large number of matrix calculations. A GPU performs many of them in parallel, so training is much faster than on a CPU. GPU memory limits the model size and batch size.

## Results
| Question | Seen in training? | Original model | Fine-tuned model |
|---|---|---|---|
| What are your opening hours? | Yes | [Add] | [Add] |
| Can you fix my broken laptop screen? | No | [Add] | [Add] |
| Are you open on Sunday? | No | [Add] | [Add] |

## LoRA and QLoRA
- **LoRA** freezes the original weights and trains small added matrices.
- **QLoRA** applies LoRA to a base model loaded in 4-bit, which saves memory.

## Limitations
- A dataset of about 30 pairs can easily cause overfitting.
- The model may still invent answers to unseen questions.
- Library versions change, so some arguments may need adjusting.
