# DeepSeek-V2 236B Training Project# 🚀 GPT Model Implementation in PyTorch



Training an open-source 236B parameter coding LLM using multi-GPU FSDP on competitive programming and algorithm datasets.A complete, production-ready implementation of GPT (Generative Pre-trained Transformer) from scratch using PyTorch.



## 🎯 Project Overview[![Tests Passing](https://img.shields.io/badge/tests-10%2F10%20passing-brightgreen)]()

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)]()

Fine-tuning DeepSeek-V2 (236B parameters, MoE architecture) to create a powerful open-source coding model specializing in competitive programming, algorithms, and software development.[![PyTorch 2.8](https://img.shields.io/badge/pytorch-2.8-orange)]()

[![License: MIT](https://img.shields.io/badge/license-Educational-lightgrey)]()

## 📊 Current Progress

## 🎯 Quick Start

**Phase 1 Status:**

- **Training Steps:** 720 / 4,686 (15.4% complete)```python

- **Loss Reduction:** 24.1 → 0.28 (87% improvement)from gpt_model import create_gpt_model

- **Checkpoint:** Saved at step 500import torch

- **Hardware:** 8x NVIDIA H200 SXM (141GB VRAM each)

- **Training Time:** ~8 hours invested ($222)# Create a model

model = create_gpt_model('small')  # 30M parameters

## 🔧 Technical Specifications

# Training forward pass

**Model:**input_ids = torch.randint(0, model.config.vocab_size, (4, 64))

- Base: `deepseek-ai/DeepSeek-V2` (236B parameters, 21B active per token)targets = torch.randint(0, model.config.vocab_size, (4, 64))

- Training: LoRA fine-tuning (r=4, alpha=8)logits, loss = model(input_ids, targets)

- Trainable Parameters: 5.16M (0.0022% of total)

- Target Layers: Attention only (q_proj, k_proj, v_proj, o_proj)# Text generation

generated = model.generate(input_ids, max_new_tokens=50, temperature=0.8)

**Training Configuration:**```

- Framework: PyTorch + FSDP (Fully Sharded Data Parallel)

- Precision: BF16## 📁 Project Structure

- Batch Size: 32 (effective, across 8 GPUs)

- Learning Rate: 2e-4 with cosine schedule```

- Gradient Checkpointing: EnabledML Model/

├── gpt_model.py               # Core implementation (357 lines)

**Dataset:**├── examples.py                # 10 comprehensive examples (400+ lines)

- Phase 1: 50K curated samples × 3 epochs├── test_gpt.py               # 10 automated tests (all passing)

- Sources: CodeContests, Codeforces, USACO, HumanEval, MBPP, CodeAlpaca, CodeFeedback├── visualize_architecture.py # ASCII diagrams & visualizations

├── README.md                 # This file

## 📈 Training Plan├── QUICK_REFERENCE.md        # Quick API reference

├── PROJECT_SUMMARY.md        # Complete project overview

### Phase 1 (Current)├── INDEX.md                  # Navigation guide

- **Samples:** 50K × 3 epochs└── summary.py                # Project summary script

- **Duration:** ~55 hours```

- **Cost:** ~$1,600

- **Status:** 15% complete## 🎬 Getting Started



### Phase 2 (Planned)```bash

- **Samples:** 200K (web dev, systems, databases)# Run tests to verify everything works

- **Duration:** ~200 hourspython test_gpt.py

- **Cost:** ~$5,000

# See comprehensive examples

### Phase 3 (Future)python examples.py

- **Samples:** 1-2 million across all CS domains

- **Duration:** TBD# View architecture diagrams

- **Goal:** Top-tier open-source coding LLMpython visualize_architecture.py



## 🎓 About# See project summary

python summary.py

High school student project aimed at creating a powerful open-source coding assistant. Model will be released on HuggingFace Hub with full training code and methodology.```



**Author:** Aarav Verma  ## 🏗️ Architecture Components

**School:** Redmond High School  

**License:** Will be open-sourced upon completion### 1. **GPTConfig Class**

Stores all model hyperparameters:

## 📫 Contact- `vocab_size`: Size of the vocabulary (default: 50257 for GPT-2)

- `n_layers`: Number of transformer blocks

- GitHub: [@verma8076](https://github.com/verma8076)- `n_heads`: Number of attention heads

- Project: Training DeepSeek-V2 for competitive programming and CS education- `embedding_dim`: Dimension of embeddings and hidden states

- `context_length`: Maximum sequence length

---- `dropout`: Dropout probability

- `bias`: Whether to use bias in linear layers

*Checkpoint-500 saved and verified. Training paused due to compute budget constraints. Seeking academic/research compute grants to complete the project.*

### 2. **MultiHeadSelfAttention Layer**
Implements the core attention mechanism:
- Scaled dot-product attention
- Multiple attention heads in parallel
- Causal masking (prevents attending to future tokens)
- Query, Key, Value projections
- Output projection and dropout

**Formula:**
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

### 3. **TransformerBlock**
Combines multiple components:
- Multi-head self-attention
- Feed-forward network (2-layer MLP with GELU activation)
- Layer normalization (pre-norm architecture)
- Residual connections

**Architecture:**
```
x = x + Attention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

### 4. **GPT Model**
The main model class:
- Token embeddings
- Positional embeddings
- Stack of transformer blocks
- Final layer normalization
- Language modeling head
- Weight tying between token embeddings and output layer

## 🚀 Usage

### Basic Usage

```python
from gpt_model import GPT, GPTConfig, create_gpt_model

# Option 1: Create with custom config
config = GPTConfig(
    vocab_size=50257,
    n_layers=12,
    n_heads=12,
    embedding_dim=768,
    context_length=1024
)
model = GPT(config)

# Option 2: Use factory function for standard sizes
model = create_gpt_model('small')  # Options: 'tiny', 'small', 'medium', 'large', 'xl'
```

### Forward Pass

```python
import torch

# Prepare input (batch_size=2, seq_len=64)
idx = torch.randint(0, model.config.vocab_size, (2, 64))
targets = torch.randint(0, model.config.vocab_size, (2, 64))

# Forward pass with loss calculation
logits, loss = model(idx, targets)
print(f"Logits shape: {logits.shape}")  # (2, 64, vocab_size)
print(f"Loss: {loss.item()}")
```

### Text Generation

```python
# Start with some tokens
start_tokens = torch.randint(0, model.config.vocab_size, (1, 10))

# Generate 50 new tokens
generated = model.generate(
    start_tokens,
    max_new_tokens=50,
    temperature=0.8,  # Higher = more random
    top_k=50          # Sample from top 50 tokens
)

print(f"Generated {generated.shape[1]} tokens")
```

## 📊 Model Sizes

| Size   | Layers | Heads | Embedding Dim | Context Length | Parameters |
|--------|--------|-------|---------------|----------------|------------|
| tiny   | 4      | 4     | 256           | 512            | ~10M       |
| small  | 6      | 6     | 384           | 1024           | ~20M       |
| medium | 12     | 12    | 768           | 1024           | ~85M       |
| large  | 24     | 16    | 1024          | 1024           | ~350M      |
| xl     | 36     | 20    | 1280          | 1024           | ~775M      |

## 🔧 Running the Demo

```bash
python gpt_model.py
```

This will:
1. Create a small GPT model
2. Run a forward pass with random data
3. Demonstrate text generation
4. Display model statistics

## 💡 Key Features

- ✅ **Causal Self-Attention**: Proper masking for autoregressive generation
- ✅ **Pre-normalization**: LayerNorm before each sublayer (more stable training)
- ✅ **Weight Tying**: Shared weights between token embeddings and output layer
- ✅ **Efficient Implementation**: Combined QKV projection for speed
- ✅ **Flexible Configuration**: Easy to create models of different sizes
- ✅ **Text Generation**: Built-in generation with temperature and top-k sampling

## 📚 Training (Not Included)

To train this model, you'll need:
1. A tokenizer (e.g., GPT-2 tokenizer from Hugging Face)
2. Training data (text corpus)
3. Training loop with optimizer (AdamW recommended)
4. Learning rate scheduler (cosine decay)

Example training loop structure:
```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for batch in dataloader:
    idx, targets = batch
    logits, loss = model(idx, targets)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 🎓 References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) - GPT-2 paper
- [Improving Language Understanding by Generative Pre-Training](https://s3-us-west-2.amazonaws.com/openai-assets/research-covers/language-unsupervised/language_understanding_paper.pdf) - GPT-1 paper

## 📄 License

This is educational code for learning purposes.
