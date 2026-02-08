# 🧠 LLM from Scratch: Understanding Transformers with GPT-2

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An **educational, hands-on project** to understand how transformer-based language models work by experimenting with GPT-2. Perfect for Day 1 learners!

> 🎯 **Goal:** Understand transformers through code, not just theory.

---

## 📚 Table of Contents
- [What You'll Learn](#what-youll-learn)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Interactive Experiments](#interactive-experiments)
- [Key Concepts](#key-concepts)
- [Code Walkthrough](#code-walkthrough)
- [Under the Hood](#under-the-hood)
- [Why Transformers > RNNs](#why-transformers--rnns)
- [Next Steps](#next-steps)
- [Resources](#resources)

---

## 🎓 What You'll Learn

After completing this project, you'll understand:

✅ **Tokenization** - How text becomes numbers (BPE algorithm)  
✅ **Embeddings** - How 768-dimensional vectors encode meaning  
✅ **Positional Encoding** - How transformers track word order  
✅ **Self-Attention** - How models understand word relationships  
✅ **Temperature** - How to control creativity in generation  
✅ **Sampling Strategies** - Greedy vs probabilistic sampling  
✅ **Autoregressive Generation** - How GPT generates text step-by-step  

**Plus:** You'll see actual attention weights, probability distributions, and token-by-token generation!

---

## ⚡ Quick Start

### Installation
```bash
# 1. Clone the repository
git clone https://github.com/yourusername/LLM-from-scratch-understanding.git
cd LLM-from-scratch-understanding

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the experiments!
python generator.py
```

**First run downloads GPT-2 (~500MB)** - be patient! ☕

---

## 📁 Project Structure
```
LLM-from-scratch-understanding/
│
├── generator.py              # Main script with 5 interactive experiments
├── requirements.txt          # Python dependencies
├── README.md                 # You are here!
├── .gitignore               # Git ignore rules
│
└── examples/
    └── sample_outputs.txt   # Example outputs from all experiments
```

---

## 🧪 Interactive Experiments

The project includes **5 hands-on experiments** that run interactively:

### **Experiment 1: Tokenization Deep Dive** 🔤
**What:** See exactly how BPE (Byte-Pair Encoding) splits text  
**Why:** Understand why "hello" ≠ " hello" in tokenization  
**Learn:** Subword tokenization, vocabulary size tradeoffs
```
Text                 Tokens                          # Tokens
hello                ['hello']                       1
 hello               ['▁hello']                      1
unhappiness          ['un', 'happiness']             2
```

### **Experiment 2: Temperature Extremes** 🌡️
**What:** Generate same prompt with different temperatures (0.1 → 2.0)  
**Why:** Learn how to control creativity vs coherence  
**Learn:** Softmax, probability distributions, sampling
```
Temp 0.1:  Very focused, repetitive, safe
Temp 1.0:  Balanced, coherent
Temp 2.0:  Creative, risky, sometimes nonsense
```

### **Experiment 3: Embedding Exploration** 🎨
**What:** Peek at the actual 768-dimensional vectors  
**Why:** See how words become numbers  
**Learn:** Word embeddings, learned representations
```
'king' (token ID: 1516)
   First 10 dims: [0.23, -0.45, 0.67, ..., 0.12]
   Full shape: (768,)  ← 768 dimensions!
```

### **Experiment 4: Attention Visualization** 👁️
**What:** See actual attention weights between words  
**Why:** Understand self-attention mechanism  
**Learn:** Query-Key-Value, multi-head attention
```
ATTENTION MATRIX:
         The    cat    sat    on     the    mat
The   |  0.42  0.15  0.08  0.10  0.12  0.13
cat   |  0.35  0.45  0.05  0.05  0.05  0.05  ← 'cat' attends to 'The'!
sat   |  0.10  0.25  0.50  0.05  0.05  0.05
```

### **Experiment 5: Sampling Strategies** 🎲
**What:** Compare greedy vs probabilistic sampling  
**Why:** Understand different text generation approaches  
**Learn:** Deterministic vs stochastic generation
```
GREEDY:    "In 2050, the world will be very different..."
SAMPLING:  "In 2050, quantum computers might revolutionize..."
```

---

## 🔑 Key Concepts

### 1. **Tokenization (BPE)**

**The Problem:** Computers don't understand words.

**The Solution:** Break text into subword tokens
```python
"The future of AI is exciting!" 
→ ['The', '▁future', '▁of', '▁AI', '▁is', '▁exciting', '!']
→ [464, 2003, 286, 9552, 318, 7895, 0]  # Token IDs
```

**Why Subwords?**
- ✅ Handles unknown words (split into known pieces)
- ✅ Smaller vocabulary (50,257 vs millions)
- ✅ "artificial" = "art" + "ificial" if rare

### 2. **Embeddings**

**Token IDs → Dense Vectors**

Each token ID becomes a 768-dimensional vector:
```python
Token ID 464 ("The") → [0.23, -0.45, 0.67, ..., 0.12]  # 768 numbers
```

**Why 768 dimensions?**
- Captures meaning, grammar, context
- Similar words = similar vectors
- Learned during training on massive text

### 3. **Self-Attention**

**How it works:**
```
"The cat sat on the mat"

When processing "cat":
1. Query: What am I looking for?
2. Keys: What do other words contain?
3. Values: What information to use?

Result: "cat" attends to "The" (65%) and "mat" (20%)
```

**Why it's powerful:**
- Any word can attend to any other word
- No distance limit (vs RNNs)
- Parallelizable (fast on GPUs)

### 4. **Decoder-Only Architecture (GPT-2)**
```
INPUT: "Once upon a time"
         ↓
    [Embedding Layer]
         ↓
    [Positional Encoding]  ← Add position info
         ↓
    ┌────────────────┐
    │  Layer 1       │
    │  - Attention   │  ← Masked (can't see future)
    │  - FFN         │
    └────────────────┘
         ↓
    ... (12 layers total)
         ↓
    [Output Layer]
         ↓
    Probabilities for next word
```

**Key difference from original Transformer:**
- ❌ No encoder (not translating)
- ✅ Just decoder (continuing text)
- Uses masked self-attention (can't peek ahead)

### 5. **Temperature & Sampling**

**Temperature** scales probabilities:
```python
Logits:  [2.0, 1.5, 1.0, 0.5]

Temperature 0.5:  [0.55, 0.30, 0.10, 0.05]  ← More focused
Temperature 1.0:  [0.42, 0.31, 0.17, 0.10]  ← Balanced  
Temperature 2.0:  [0.28, 0.25, 0.24, 0.23]  ← More random
```

**Sampling Strategy:**
- **Greedy:** Always pick highest probability (boring but safe)
- **Sampling:** Random pick based on distribution (creative)

---

## 💻 Code Walkthrough

### Main Components

#### 1. **`setup_model_and_tokenizer()`**
```python
# Loads GPT-2 small (117M parameters)
# - 12 transformer layers
# - 12 attention heads per layer
# - 768 embedding dimensions
# - 50,257 vocabulary size
```

#### 2. **`demonstrate_tokenization()`**
```python
# Shows BPE in action
# Explains Ġ symbol (space marker)
# Visualizes tokens → IDs
```

#### 3. **`generate_simple()`**
```python
# Uses Hugging Face's .generate()
# Shows temperature effects
# Clean, high-level generation
```

#### 4. **`generate_step_by_step()`**
```python
# Manual token-by-token generation
# Shows probabilities at each step
# Educational - see exactly what happens!
```

#### 5. **Experiment Functions**
```python
explore_tokenization()           # Exp 1
compare_extreme_temperatures()   # Exp 2  
peek_at_embeddings()            # Exp 3
visualize_attention()           # Exp 4
compare_sampling_strategies()   # Exp 5
```

---

## 🔬 Under the Hood

### What Happens When You Generate Text?

**Step-by-step for: "Once upon a time" → "Once upon a time, there lived..."**
```
1. TOKENIZATION
   "Once upon a time" → [7454, 2402, 257, 640]

2. EMBEDDING
   [7454, 2402, 257, 640] → [[0.1, 0.5, ...], [0.3, 0.2, ...], ...]
                            4 tokens × 768 dimensions each

3. POSITIONAL ENCODING
   Add position info: [[0.1+0.0, 0.5+1.0, ...], ...]

4. SELF-ATTENTION (×12 layers)
   Each token attends to all previous tokens
   144 attention heads total (12 layers × 12 heads)

5. FEED-FORWARD NETWORKS
   Process attention outputs
   Non-linear transformations

6. OUTPUT LAYER
   768 dims → 50,257 dims (vocab size)
   
7. SOFTMAX
   Raw scores → probabilities
   [0.02, 0.15, 0.45, ...]  ← ", there" has 45%!

8. SAMPLING
   Pick next token based on probabilities
   
9. REPEAT
   Add token, generate next one
   Continue until max_length or <EOS>
```

**Key Insight:** This happens **12 times** (12 layers), building deeper understanding at each layer!

---

## 🚀 Why Transformers > RNNs

| Feature | RNN | Transformer |
|---------|-----|-------------|
| **Processing** | Sequential (slow) | Parallel (fast) |
| **Long dependencies** | Forgets (vanishing gradient) | Direct connections via attention |
| **Training time** | Days/weeks | Hours/days (same data) |
| **Parallelization** | Poor (sequential bottleneck) | Excellent (GPU-optimized) |
| **Max context** | ~50-100 tokens | 512-2048+ tokens |

### Visual Comparison

**RNN:**
```
Word1 → [RNN] → hidden1 → [RNN] → hidden2 → [RNN] → hidden3
                   ↓                  ↓                ↓
                Output1            Output2         Output3

Problem: Word1 info "fades" by the time we reach Word3
```

**Transformer:**
```
Word1 ──┐
Word2 ──┼→ [Attention] → All words see all words!
Word3 ──┘

Advantage: Direct connections, no fading
```

### The Breakthrough

**Before Transformers (2017):**
- Translation BLEU: ~28
- Training: Weeks
- Max sequence: ~100 tokens

**After Transformers:**
- Translation BLEU: ~35+
- Training: Days (with good GPUs)
- Max sequence: 512-4096+ tokens
- **Enabled:** GPT, BERT, ChatGPT, Claude!

---

## 📊 Example Outputs

Check `examples/sample_outputs.txt` for:
- Full tokenization breakdowns
- Step-by-step generation logs
- Temperature comparison outputs
- Attention weight matrices

---

## 🎯 Next Steps

### Immediate (After This Project)

1. **Experiment with prompts** - Try your own!
2. **Adjust hyperparameters** - Change temperature, max_length
3. **Try GPT-2 medium/large** - `model_name="gpt2-medium"`
4. **Visualize all attention heads** - Loop through all 144

### Intermediate

5. **Fine-tune on your own text** - Train on custom dataset
6. **Build custom tokenizer** - Train BPE from scratch
7. **Implement beam search** - Better generation quality
8. **Add top-k/top-p sampling** - Nucleus sampling

### Advanced

9. **Read "Attention is All You Need" paper** - Original transformer
10. **Implement transformer from scratch** - PyTorch
11. **Study BERT vs GPT** - Encoder vs decoder
12. **Explore modern variants** - T5, LLaMA, GPT-4 architecture

---

## 📚 Learning Resources

### Must-Read (Beginner-Friendly)
- 📖 [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Visual guide
- 🎥 [StatQuest: Transformers](https://www.youtube.com/watch?v=zxQyTK8quyY) - Clear video explanation
- 📘 [Hugging Face Course](https://huggingface.co/course) - Hands-on tutorials

### Technical Deep Dives
- 📄 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original paper
- 📄 [GPT-2 Paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- 📖 [The Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html) - Code walkthrough

### Community
- 💬 [Hugging Face Forums](https://discuss.huggingface.co/)
- 💬 [r/MachineLearning](https://reddit.com/r/MachineLearning)

---

## 🤝 Contributing

This is a learning project! If you find improvements:
1. Fork the repo
2. Create your feature branch
3. Add educational comments!
4. Submit a pull request

---

## 📄 License

MIT License - Feel free to learn and share!

---

## 🎉 You Did It!

You've built an educational transformer project from scratch. You now understand:
- How tokenization breaks text apart
- How embeddings encode meaning
- How attention finds relationships
- How transformers generate text

**This is the foundation of modern AI!** 🚀

---

## 📬 Questions?

Open an issue or reach out - learning is better together!

**Happy Learning!** 🧠✨