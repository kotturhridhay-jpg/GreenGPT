# ShaunGPT — Understanding Intelligence, One Token at a Time 🤖

### Four GPT Implementations. One Journey Through Artificial Intelligence.

**ShaunGPT** is a collection of experimental GPT-style language models built to explore the foundations, mathematics, architecture, and engineering behind modern generative AI.

The project began with a decoder-only Transformer implemented using Python and NumPy, progressed into PyTorch, evolved into a modern Transformer architecture, and expanded into a specialized scientific-text generation model.

The repository brings together four implementations:

1. **ShaunPy** — A GPT built from scratch using Python and NumPy, with manually implemented forward and backward propagation.
2. **ShaunTorch** — A PyTorch implementation exploring automatic differentiation and optimized tensor operations.
3. **StarkGPT** — A modern Transformer incorporating RMSNorm, RoPE, Causal SDPA, and SwiGLU.
4. **ScientificShaun** — A larger scientific-text generation model featuring SentencePiece tokenization, Grouped-Query Attention, and a dedicated training pipeline.

Each project explores a different aspect of language-model development, from understanding neural-network mathematics to experimenting with domain-specific text generation.

---

---

# 🚀 The Four Projects

| Project | Framework | Primary Objective |
|---|---|---|
| ShaunPy | Python + NumPy | Understand neural networks through manual implementation |
| ShaunTorch | PyTorch | Explore automatic differentiation and framework-based training |
| StarkGPT | Modern PyTorch | Experiment with modern Transformer architecture |
| ScientificShaun | PyTorch + SentencePiece | Generate research-style scientific text |

## 1. ShaunPy — The Foundation

### A GPT-Style Language Model Built from Scratch

ShaunPy is the original implementation of the ShaunGPT project.

It was developed using Python and NumPy to explore how a GPT-style language model works internally without depending on a deep-learning framework for automatic gradient computation.

The implementation focuses on the mathematical foundations of neural networks, including forward propagation, backpropagation, attention, normalization, and optimization.

### Key Features

- Pure Python and NumPy implementation.
- Manually implemented forward propagation.
- Analytical backward propagation.
- Custom token embeddings.
- Manual multi-head self-attention.
- Causal attention masking.
- Manual Layer Normalization.
- Custom Adam optimizer.
- Cross-entropy loss.
- Autoregressive character-level text generation.
- Dynamically constructed character vocabulary.

### Architecture Configuration

| Parameter | Configuration |
|---|---:|
| Architecture | Decoder-only Transformer |
| Framework | Python + NumPy |
| Normalization | LayerNorm |
| Position Encoding | Sinusoidal |
| Attention | Manual Causal Multi-Head Attention |
| Feed-Forward | Linear → ReLU → Linear |
| Transformer Blocks | 4 |
| Embedding Dimension | 320 |
| Attention Heads | 5 |
| Head Dimension | 64 |
| Context Length | 256 |
| Optimizer | Adam |
| Loss | Cross-Entropy |
| Execution | CPU |

### How It Works

1. Text is converted into character IDs.
2. Character embeddings represent the input sequence.
3. Positional encodings provide sequence-position information.
4. Causal multi-head attention processes relationships between earlier characters.
5. Feed-forward layers transform the representations.
6. The output layer predicts the next character.
7. The loss is calculated and gradients are manually propagated backward.
8. The Adam optimizer updates model parameters.

### Main Objective

ShaunPy focuses on understanding the mathematics behind language models, particularly how gradients, attention mechanisms, and optimization work internally.

---

## 2. ShaunTorch — The PyTorch Implementation

### Moving from Manual Mathematics to Deep-Learning Frameworks

ShaunTorch is the PyTorch-based evolution of ShaunPy.

It retains the general decoder-only Transformer design while using PyTorch's automatic differentiation and tensor operations.

This implementation demonstrates how a manually developed neural network can be translated into a framework-based deep-learning model.

### Key Features

- PyTorch-based implementation.
- Automatic differentiation using autograd.
- Optimized tensor operations.
- Token embedding layer.
- Sinusoidal positional encoding.
- Multi-head causal self-attention.
- PyTorch LayerNorm.
- ReLU-based feed-forward network.
- Adam optimizer with weight decay.
- Cross-entropy training objective.
- Autoregressive character-level generation.
- Technical reporting engine.

### Architecture Configuration

| Parameter | Configuration |
|---|---:|
| Architecture | Decoder-only Transformer |
| Framework | PyTorch |
| Numerical Precision | float64 |
| Normalization | `nn.LayerNorm` |
| Position Encoding | Sinusoidal |
| Attention | Manual Multi-Head Attention |
| Feed-Forward | Linear → ReLU → Linear |
| Transformer Blocks | 4 |
| Embedding Dimension | 320 |
| Attention Heads | 5 |
| Head Dimension | 64 |
| Context Length | 256 |
| Optimizer | Adam |
| Weight Decay | 0.01 |
| Loss | Cross-Entropy |
| Execution | CPU |

### Technical Reporting Engine

ShaunTorch includes reporting functionality for inspecting the model and its training process.

The reporting system covers information such as:

- Model identification.
- Architecture configuration.
- Parameter statistics.
- Memory footprint.
- Dataset information and splits.
- Training configuration.
- Training and validation metrics.

### How It Works

1. The dataset is converted into character IDs.
2. The model creates token embeddings.
3. Positional encodings are added to the embeddings.
4. Multi-head attention processes the sequence.
5. Layer normalization and feed-forward layers transform the representations.
6. The model predicts the next character.
7. PyTorch autograd computes gradients automatically.
8. Adam updates the model parameters.

### Main Objective

ShaunTorch demonstrates how PyTorch simplifies model development while preserving the fundamental architecture and mathematical ideas explored in ShaunPy.

---

## 3. StarkGPT — The Modern Transformer

### Exploring Modern Transformer Architecture

StarkGPT is the third implementation and a significant architectural evolution of the original ShaunGPT models.

It replaces several conventional Transformer components with more modern alternatives.

The main architectural upgrades are:

- RMSNorm instead of conventional LayerNorm.
- Rotary Position Embeddings instead of additive sinusoidal embeddings.
- Causal Scaled Dot-Product Attention instead of manually calculated attention.
- SwiGLU instead of a conventional ReLU feed-forward network.

Despite these changes, StarkGPT retains a compact decoder-only architecture and character-level generation objective.

### Key Features

- Modern PyTorch implementation.
- RMSNorm.
- Rotary Position Embeddings (RoPE).
- PyTorch Causal Scaled Dot-Product Attention.
- SwiGLU feed-forward network.
- Multi-head self-attention.
- Causal attention.
- Residual connections.
- Character-level tokenization.
- Autoregressive text generation.
- Temperature-based sampling.
- Top-k sampling.
- Technical model and training reports.

### Architecture Configuration

| Parameter | Configuration |
|---|---:|
| Architecture | Decoder-only Transformer |
| Framework | PyTorch |
| Numerical Precision | float64 |
| Normalization | RMSNorm |
| Position Encoding | RoPE |
| Attention | Causal SDPA |
| Feed-Forward | SwiGLU |
| Transformer Blocks | 4 |
| Embedding Dimension | 320 |
| Attention Heads | 5 |
| Head Dimension | 64 |
| Context Length | 256 |
| Optimizer | Adam |
| Weight Decay | 0.01 |
| Loss | Cross-Entropy |
| Execution | CPU |

### Core Architectural Components

#### RMSNorm

Root Mean Square Normalization normalizes activations using their root mean square.

Unlike conventional LayerNorm, RMSNorm does not subtract the mean of the activations.

It provides a simpler normalization operation used in several modern Transformer architectures.

#### Rotary Position Embeddings (RoPE)

RoPE introduces positional information by rotating query and key representations according to their sequence positions.

This allows positional relationships to be incorporated directly into the attention mechanism.

#### Causal Scaled Dot-Product Attention

StarkGPT uses:

`torch.nn.functional.scaled_dot_product_attention`

with causal attention enabled.

Causal masking ensures that a token cannot attend to future positions, preserving autoregressive language-model behavior.

#### SwiGLU

SwiGLU replaces the traditional ReLU-based feed-forward network with a gated architecture.

Its mathematical formulation is:

SwiGLU(x) = W3(SiLU(W1x) ⊙ W2x)

The gating mechanism combines two transformed representations before projecting the result back into the model dimension.

### StarkGPT Architecture Flow

```text
                    Input Text
                        |
                        v
                   Character IDs
                        |
                        v
                  Token Embeddings
                        |
                        v
              +----------------------+
              | Transformer Block 1  |
              |                      |
              |       RMSNorm        |
              |          |           |
              |      Q / K / V       |
              |          |           |
              |         RoPE         |
              |          |           |
              |      Causal SDPA     |
              |          |           |
              |  Residual Connection |
              |          |           |
              |       RMSNorm        |
              |          |           |
              |        SwiGLU         |
              |          |           |
              |  Residual Connection |
              +----------------------+
                        |
                        v
              Transformer Blocks 2–4
                        |
                        v
                   Final RMSNorm
                        |
                        v
                Output Projection
                        |
                        v
               Character Probabilities
                        |
                        v
              Next-Character Prediction
                        |
                        v
                Autoregressive Loop
                        |
                        v
                  Generated Text
```

### Main Objective

StarkGPT explores how modern Transformer components can be implemented in a compact language model while retaining the educational character-generation task.

---

## 4. ScientificShaun — Scientific Text Generation

### A Specialized Language Model for Research-Style Writing

ScientificShaun is the fourth and most ambitious implementation in the ShaunGPT collection.

Unlike the earlier three models, which focus on character-level text generation using Tiny Shakespeare, ScientificShaun is designed for **scientific-text generation**.

It uses a larger decoder-only Transformer architecture with SentencePiece subword tokenization and a dedicated scientific-text training pipeline.

The goal is to generate research-style paragraphs from a topic, title, or starting prompt.

### Key Features

- PyTorch-based decoder-only Transformer.
- SentencePiece BPE tokenizer.
- Target vocabulary of 16,000 tokens.
- Byte fallback support.
- RMSNorm.
- Rotary Position Embeddings (RoPE).
- Grouped-Query Attention (GQA).
- SwiGLU feed-forward network.
- Tied token embeddings and output projection.
- AdamW optimizer.
- Learning-rate warmup.
- Cosine learning-rate decay.
- CUDA automatic mixed precision where supported.
- Document-level training and validation split.
- Reusable tokenized dataset caches.
- Training and validation loss evaluation.
- Best and latest checkpoint saving.
- Automatic checkpoint resumption.
- Early stopping.
- Temperature sampling.
- Top-k sampling.
- Top-p sampling.
- Configurable generation length.

### Architecture Configuration

| Parameter | Configuration |
|---|---:|
| Architecture | Decoder-only Llama-style Transformer |
| Framework | PyTorch |
| Tokenizer | SentencePiece BPE |
| Target Vocabulary | 16,000 |
| Embedding Dimension | 512 |
| Transformer Layers | 7 |
| Attention Heads | 8 |
| Key/Value Heads | 4 |
| Hidden Dimension | 1,408 |
| Maximum Context Length | 2,048 |
| Normalization | RMSNorm |
| Position Encoding | RoPE |
| Attention | Grouped-Query Attention |
| Feed-Forward | SwiGLU |
| Optimizer | AdamW |
| Dropout | 0.0 |
| Default Training Steps | 20,000 |
| Default Batch Size | 8 |
| Learning Rate | 0.0003 |
| Weight Decay | 0.1 |
| Execution | Automatic device selection |

*The target vocabulary is not necessarily the final vocabulary size. SentencePiece can produce fewer than 16,000 tokens depending on the training corpus.*

### Model Statistics

ScientificShaun's default configuration contains approximately:

**28.84 million parameters.**

Its token embeddings are tied to the output projection, reducing redundant parameters.

### Core Architectural Components

#### SentencePiece BPE Tokenization

Unlike the character-level tokenizer used in the first three models, ScientificShaun uses SentencePiece BPE.

This breaks text into subword units rather than treating every character as an independent token.

Benefits include:
- More compact text representation.
- Better handling of common words and subword patterns.
- More efficient use of the context window for ordinary text.
- Byte fallback for coverage of unusual text.

#### RMSNorm

ScientificShaun uses RMSNorm to normalize hidden representations throughout the Transformer.

#### Rotary Position Embeddings

RoPE introduces position-dependent rotations into query and key representations, allowing the attention mechanism to incorporate positional relationships.

#### Grouped-Query Attention

ScientificShaun uses Grouped-Query Attention with eight query heads and four key/value heads.

Multiple query heads share key/value representations, reducing key/value projection and attention-cache requirements compared with using a separate key/value head for every query head.

#### SwiGLU

The feed-forward network uses a gated SiLU-based architecture:

SwiGLU(x) = W3(SiLU(W1x) ⊙ W2x)

#### Tied Embeddings

The input token embedding matrix is also used for the output projection.

This reduces the number of independently learned parameters.

### ScientificShaun Training Pipeline

ScientificShaun includes a dedicated data-processing and training system. It's trained on arxiv-papers-0000.json.gz in:
https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/tree/main

**1. Dataset loading**

Supports:
- JSONL datasets.
- JSON arrays.
- Gzip-compressed JSON and JSONL files.
- Text extraction from records containing a `text` field.

**2. Document-level splitting**

Documents are divided into training and validation sets rather than splitting arbitrary token positions.

This helps prevent fragments of the same document from appearing in both splits.

**3. Tokenizer training**

SentencePiece BPE is trained using the training documents.

The tokenizer supports byte fallback and is saved for reuse.

**4. Token cache construction**

Documents are tokenized and stored in reusable uint16 memory-mapped caches.

Separate training and validation caches support efficient sampling during training.

**5. Model training**

The model is trained using randomly sampled context windows and next-token prediction.

**6. Validation**

Training and validation losses are periodically evaluated to monitor model learning.

**7. Checkpoint management**

ScientificShaun supports:
- Saving the latest checkpoint.
- Saving the best validation checkpoint.
- Resuming from existing checkpoints.
- Tracking validation improvement.

**8. Early stopping**

Training can stop when validation performance fails to improve for the configured patience period.

### ScientificShaun Generation

ScientificShaun is intended to generate research-style text using a prompt or topic.

Generation includes:
- Temperature-based sampling.
- Top-k sampling.
- Top-p sampling.
- Configurable output length.
- EOS-based stopping.
- Checkpoint-based inference.

Example prompt:

```text
The role of artificial intelligence in scientific discovery
```

The trained model attempts to continue the prompt with scientific-style text based on patterns learned from its training dataset.

### Main Objective

ScientificShaun explores how a larger Transformer, subword tokenization, document-based training, and domain-specific text data can be combined into a specialized scientific-text generator.

It is an experimental language model, not a verified scientific reasoning system. Generated research-style content must be independently checked for factual accuracy.

---

# 🧠 Architecture Comparison

The four models share a decoder-only language-model foundation but differ in their implementation, tokenization, architecture, and intended use.

| Component | ShaunPy | ShaunTorch | StarkGPT | ScientificShaun |
|---|---|---|---|---|
| Framework | NumPy | PyTorch | PyTorch | PyTorch |
| Tokenization | Character | Character | Character | SentencePiece BPE |
| Architecture | Decoder-only | Decoder-only | Decoder-only | Decoder-only |
| Normalization | LayerNorm | LayerNorm | RMSNorm | RMSNorm |
| Position Encoding | Sinusoidal | Sinusoidal | RoPE | RoPE |
| Attention | Manual Causal MHA | Manual MHA | Causal SDPA | GQA |
| Feed-Forward | ReLU | ReLU | SwiGLU | SwiGLU |
| Embedding Dimension | 320 | 320 | 320 | 512 |
| Transformer Layers | 4 | 4 | 4 | 7 |
| Attention Heads | 5 | 5 | 5 | 8 |
| KV Heads | — | — | — | 4 |
| Context Length | 256 | 256 | 256 | 2,048 |
| Optimizer | Adam | Adam | Adam | AdamW |
| Primary Task | Character Generation | Character Generation | Character Generation | Scientific Text Generation |

*The configurations above describe the documented defaults. Different tokenizers and training datasets mean that direct parameter or performance comparisons require controlled experiments.*

---

# ⚙️ Core Technologies

| Technology | Used In | Purpose |
|---|---|---|
| Python | All projects | Core programming language |
| NumPy | ShaunPy | Numerical computation and manual gradients |
| PyTorch | ShaunTorch, StarkGPT, ScientificShaun | Tensor operations and model training |
| Character Tokenization | First three models | Character-level language modeling |
| SentencePiece | ScientificShaun | Subword tokenization |
| LayerNorm | ShaunPy, ShaunTorch | Activation normalization |
| RMSNorm | StarkGPT, ScientificShaun | RMS-based normalization |
| Sinusoidal Encoding | ShaunPy, ShaunTorch | Positional information |
| RoPE | StarkGPT, ScientificShaun | Rotary positional encoding |
| SDPA | StarkGPT | Scaled dot-product attention |
| GQA | ScientificShaun | Shared key/value attention heads |
| SwiGLU | StarkGPT, ScientificShaun | Gated feed-forward network |
| Adam | First three models | Parameter optimization |
| AdamW | ScientificShaun | Decoupled weight-decay optimization |

---

# 📚 Datasets and Training

ShaunGPT contains two different training approaches.

## Tiny Shakespeare — ShaunPy, ShaunTorch, and StarkGPT

The first three models use the Tiny Shakespeare corpus, stored as `input.txt`.

The corpus is converted into character IDs and processed as contiguous sequences for autoregressive next-character prediction.

### Documented Default Configuration

| Parameter | Value |
|---|---:|
| Dataset | Tiny Shakespeare |
| Training Split | 90% |
| Validation Split | 10% |
| Training Steps | 3,000 |
| Batch Size | 32 |
| Context Length | 256 |
| Learning Rate | 0.0003 |
| Dropout | 0.20 |
| Random Seed | 42 |

## Scientific Dataset — ScientificShaun

ScientificShaun uses a separate scientific-text dataset.

It supports JSONL and JSON-array formats, including gzip-compressed files.

Example JSONL structure:

```json
{"text": "Neural networks are computational models that learn patterns from data."}
{"text": "Transformer architectures use attention mechanisms to model relationships between tokens."}
```

The model:
1. Loads scientific documents.
2. Separates training and validation documents.
3. Trains or loads a SentencePiece tokenizer.
4. Converts documents into token sequences.
5. Builds token caches.
6. Trains the model on sampled context windows.
7. Evaluates validation loss.
8. Saves checkpoints and supports resumption.

### ScientificShaun Default Training Settings

| Parameter | Value |
|---|---:|
| Training Steps | 20,000 |
| Batch Size | 8 |
| Context Length | 2,048 |
| Learning Rate | 0.0003 |
| Minimum Learning Rate | 0.00003 |
| Warmup Steps | 500 |
| Weight Decay | 0.1 |
| Gradient Clipping | 1.0 |
| Validation Fraction | 0.02 |
| Evaluation Interval | 500 |
| Evaluation Batches | 20 |
| Checkpoint Interval | 250 |
| Early-Stopping Patience | 10 |

*Actual training duration and results depend on hardware, dataset size, and configuration. A configured training run does not imply that the model has completed training.*

---

# 💻 Installation

## Requirements

The projects use the following primary libraries:

- Python 3.11
- NumPy
- PyTorch
- SentencePiece

Install the dependencies:

```bash
pip install numpy torch sentencepiece
```

For hardware-specific PyTorch installation instructions, visit:

https://pytorch.org/get-started/locally/

---

# ▶️ Running the Models

## ShaunPy

Run the NumPy implementation:

```bash
python Shaun.py
```

This executes the educational GPT implementation with manually implemented neural-network operations.

## ShaunTorch

Run the PyTorch implementation:

```bash
python ShaunTorch.py
```

This executes the framework-based implementation using PyTorch autograd.

## StarkGPT

Run the modern Transformer implementation:

```bash
python StarkGPT.py
```

Example custom training configuration:

```bash
python StarkGPT.py --steps 5000 --batch-size 64 --seq-len 256
```

## ScientificShaun

Check the available commands:

```bash
python ScientificShaun.py --help
```

ScientificShaun provides separate training and generation workflows.

For generation, use a trained checkpoint and provide a scientific prompt through the arguments supported by its CLI.

---

# 📊 Project Development Progression

The four implementations represent different stages of language-model engineering.

| Stage | Project | Engineering Focus |
|---|---|---|
| 1 | ShaunPy | Understanding the mathematics behind neural networks |
| 2 | ShaunTorch | Implementing neural networks with PyTorch |
| 3 | StarkGPT | Exploring modern Transformer architecture |
| 4 | ScientificShaun | Building a specialized scientific-text generation pipeline |

The progression moves from fundamental neural-network implementation toward larger and more specialized language-model experiments.

---

# 🔬 Limitations and Research Scope

ShaunGPT is an educational and experimental collection of language models.

Each implementation has a different scope and should be evaluated according to its intended purpose.

- ShaunPy, ShaunTorch, and StarkGPT are trained for character-level text generation using Tiny Shakespeare.
- ScientificShaun is designed for scientific-style text generation using a separate subword-tokenized dataset.
- Larger architecture does not automatically guarantee better generation quality.
- Dataset quality, diversity, and deduplication affect model performance.
- Generated content may contain factual errors, grammatical problems, or unsupported claims.
- ScientificShaun should not be treated as a scientific authority or a replacement for peer-reviewed research.
- Full training runs and held-out evaluation are necessary before making claims about model quality.

---

---

# 👨‍💻 Project Philosophy

> Understanding intelligence begins with understanding how machines learn.

ShaunGPT is built around the idea that the best way to understand modern artificial intelligence is to explore its foundations, implement its components, and progressively improve the architecture.

From manually calculating gradients in NumPy, to using PyTorch, experimenting with modern Transformer components, and developing a scientific-text generator, each implementation represents another step in exploring generative AI.

**Four models. Four approaches. One continuous learning journey.**

# ShaunGPT — Understanding Intelligence, One Token at a Time. 🤖
