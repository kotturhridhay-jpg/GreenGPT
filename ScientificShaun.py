from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, TextIO

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    vocab_size: int = 16_000
    dim: int = 512
    n_layers: int = 7
    n_heads: int = 8
    n_kv_heads: int = 4
    hidden_dim: int = 1408
    max_seq_len: int = 2048
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0


DEFAULT_CONFIG = ModelConfig()
CACHE_VERSION = "scientificshaun_sp_bpe_docsplit_v1"
CACHE_DTYPE = np.uint16


# ---------------------------------------------------------------------------
# Dataset readers
# ---------------------------------------------------------------------------

def open_text_file(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace")
    return path.open("r", encoding="utf-8-sig", errors="replace")


def iter_json_array(fp: TextIO, chunk_size: int = 1 << 20) -> Iterator[Any]:
    """Stream elements from a top-level JSON array without loading it all."""
    decoder = json.JSONDecoder()
    buffer = ""
    pos = 0

    while True:
        if pos >= len(buffer):
            chunk = fp.read(chunk_size)
            if not chunk:
                raise ValueError(
                    "Unexpected end of file before the JSON array started.")
            buffer = chunk
            pos = 0
        while pos < len(buffer) and buffer[pos].isspace():
            pos += 1
        if pos < len(buffer):
            if buffer[pos] != "[":
                raise ValueError("Expected '[' at the start of a JSON array.")
            pos += 1
            break

    while True:
        if pos > chunk_size:
            buffer = buffer[pos:]
            pos = 0

        while pos < len(buffer) and (buffer[pos].isspace() or buffer[pos] == ","):
            pos += 1

        if pos < len(buffer) and buffer[pos] == "]":
            return

        if pos >= len(buffer):
            chunk = fp.read(chunk_size)
            if not chunk:
                raise ValueError(
                    "Unexpected end of file inside the JSON array.")
            buffer = buffer[pos:] + chunk
            pos = 0
            continue

        try:
            item, end = decoder.raw_decode(buffer, pos)
        except json.JSONDecodeError:
            chunk = fp.read(chunk_size)
            if not chunk:
                raise ValueError(
                    "Could not parse the JSON array; check that the file is valid JSON."
                )
            buffer = buffer[pos:] + chunk
            pos = 0
            continue

        yield item
        pos = end


def iter_json_records(path: Path) -> Iterator[Any]:
    """Read JSONL or a top-level JSON array, including .gz files."""
    with open_text_file(path) as fp:
        first_non_space = ""
        while True:
            ch = fp.read(1)
            if not ch:
                return
            if not ch.isspace():
                first_non_space = ch
                break
        fp.seek(0)

        if first_non_space == "[":
            yield from iter_json_array(fp)
            return

        for line_number, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}. Expected JSONL or a JSON array."
                ) from exc
            if isinstance(record, list):
                yield from record
            else:
                yield record


def iter_text_documents(path: Path) -> Iterator[str]:
    """Yield non-empty document text from the Common Pile-style `text` field."""
    for record in iter_json_records(path):
        if isinstance(record, dict):
            text = record.get("text")
        elif isinstance(record, str):
            text = record
        else:
            text = None
        if isinstance(text, str) and text.strip():
            yield text


def iter_split_text_documents(
    path: Path, validation_fraction: float, seed: int, validation: bool
) -> Iterator[str]:
    """Yield one deterministic document split; train and validation papers stay separate."""
    rng = random.Random(seed)
    for document in iter_text_documents(path):
        is_validation = rng.random() < validation_fraction
        if is_validation == validation:
            yield document


def iter_tokenizer_sentences(
    path: Path, validation_fraction: float, seed: int
) -> Iterator[str]:
    """Yield bounded chunks from training documents only for SentencePiece."""
    max_chars = 1000
    for document in iter_split_text_documents(
        path, validation_fraction, seed, validation=False
    ):
        lines = document.splitlines() or [document]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            for start in range(0, len(line), max_chars):
                chunk = line[start:start + max_chars].strip()
                if chunk:
                    yield chunk


# ---------------------------------------------------------------------------
# SentencePiece tokenizer
# ---------------------------------------------------------------------------

class ScientificTokenizer:
    """SentencePiece BPE tokenizer with explicit document BOS/EOS tokens."""

    def __init__(self, processor: spm.SentencePieceProcessor) -> None:
        self.processor = processor
        self.bos_id = int(processor.bos_id())
        self.eos_id = int(processor.eos_id())
        self.unk_id = int(processor.unk_id())
        self.vocab_size = int(processor.vocab_size())
        if self.bos_id < 0 or self.eos_id < 0:
            raise ValueError("Tokenizer must define BOS and EOS token IDs.")
        if self.vocab_size > np.iinfo(np.uint16).max:
            raise ValueError(
                "This script stores token IDs as uint16; vocab_size must be <= 65535.")

    @classmethod
    def from_file(cls, path: Path) -> "ScientificTokenizer":
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer model not found: {path}")
        return cls(spm.SentencePieceProcessor(model_file=str(path)))

    @classmethod
    def from_proto(cls, proto: bytes) -> "ScientificTokenizer":
        return cls(spm.SentencePieceProcessor(model_proto=proto))

    def encode(self, text: str) -> list[int]:
        return list(self.processor.encode(text, out_type=int))

    def decode(self, token_ids: list[int]) -> str:
        cleaned = [int(token_id) for token_id in token_ids
                   if int(token_id) not in (self.bos_id, self.eos_id)]
        return self.processor.decode(cleaned)

    def serialized_model(self) -> bytes:
        return self.processor.serialized_model_proto()


def train_tokenizer(
    data_path: Path,
    tokenizer_path: Path,
    vocab_size: int,
    threads: int,
    validation_fraction: float,
    seed: int,
    force: bool = False,
) -> ScientificTokenizer:
    if tokenizer_path.exists() and not force:
        print(f"Using existing SentencePiece tokenizer: {tokenizer_path}")
        tokenizer = ScientificTokenizer.from_file(tokenizer_path)
        if tokenizer.vocab_size != vocab_size:
            print(
                f"Note: existing tokenizer has {tokenizer.vocab_size:,} tokens; "
                f"--vocab_size={vocab_size:,} is ignored for this existing tokenizer."
            )
        return tokenizer

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    build_prefix = tokenizer_path.with_name("tokenizer_build")
    build_model = Path(str(build_prefix) + ".model")
    build_vocab = Path(str(build_prefix) + ".vocab")
    build_model.unlink(missing_ok=True)
    build_vocab.unlink(missing_ok=True)

    print(
        f"Training SentencePiece BPE tokenizer (target vocabulary: {vocab_size:,})...")
    start = time.time()
    try:
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter_tokenizer_sentences(
                data_path, validation_fraction, seed
            ),
            model_prefix=str(build_prefix),
            model_type="bpe",
            vocab_size=vocab_size,
            character_coverage=0.9999,
            byte_fallback=True,
            normalization_rule_name="identity",
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
            hard_vocab_limit=False,
            max_sentence_length=2048,
            shuffle_input_sentence=True,
            train_extremely_large_corpus=True,
            num_threads=max(1, threads),
            minloglevel=2,
        )
        if not build_model.exists():
            raise RuntimeError(
                "SentencePiece did not produce a tokenizer model file.")
        os.replace(build_model, tokenizer_path)
    finally:
        build_model.unlink(missing_ok=True)
        build_vocab.unlink(missing_ok=True)

    tokenizer = ScientificTokenizer.from_file(tokenizer_path)
    print(
        f"Tokenizer ready: {tokenizer.vocab_size:,} tokens "
        f"(BOS={tokenizer.bos_id}, EOS={tokenizer.eos_id}) "
        f"in {(time.time() - start) / 60:.1f} minutes."
    )
    return tokenizer


# ---------------------------------------------------------------------------
# Document-level train/validation token caches
# ---------------------------------------------------------------------------

def cache_paths(
    data_path: Path,
    output_dir: Path,
    tokenizer_path: Path,
    validation_fraction: float,
    seed: int,
) -> tuple[Path, Path]:
    data_stat = data_path.stat()
    tokenizer_hash = hashlib.sha256(
        tokenizer_path.read_bytes()).hexdigest()[:12]
    identity = (
        f"{data_path.name}|{data_stat.st_size}|{data_stat.st_mtime_ns}|"
        f"{tokenizer_hash}|{validation_fraction:.8f}|{seed}|{CACHE_VERSION}"
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    cache_dir = output_dir / "token_cache"
    stem = f"{data_path.stem}.{digest}"
    return cache_dir / f"{stem}.train.u16", cache_dir / f"{stem}.validation.u16"


def build_token_caches(
    data_path: Path,
    train_cache: Path,
    validation_cache: Path,
    tokenizer: ScientificTokenizer,
    validation_fraction: float,
    seed: int,
    force: bool = False,
) -> tuple[int, int]:
    if (
        train_cache.exists() and validation_cache.exists()
        and train_cache.stat().st_size >= 2
        and validation_cache.stat().st_size >= 2
        and not force
    ):
        train_count = train_cache.stat().st_size // np.dtype(CACHE_DTYPE).itemsize
        validation_count = validation_cache.stat().st_size // np.dtype(CACHE_DTYPE).itemsize
        print("Using existing document-level token caches.")
        return train_count, validation_count

    train_cache.parent.mkdir(parents=True, exist_ok=True)
    train_tmp = train_cache.with_name(train_cache.name + ".building")
    validation_tmp = validation_cache.with_name(
        validation_cache.name + ".building")
    rng = random.Random(seed)
    documents_train = documents_validation = skipped = 0
    tokens_train = tokens_validation = 0
    start_time = time.time()

    try:
        with train_tmp.open("wb") as train_out, validation_tmp.open("wb") as validation_out:
            for record in iter_json_records(data_path):
                if isinstance(record, dict):
                    text = record.get("text")
                elif isinstance(record, str):
                    text = record
                else:
                    text = None

                if not isinstance(text, str) or not text.strip():
                    skipped += 1
                    continue

                ids = tokenizer.encode(text)
                if not ids:
                    skipped += 1
                    continue
                document_ids = np.asarray(
                    [tokenizer.bos_id, *ids, tokenizer.eos_id], dtype=CACHE_DTYPE
                )
                is_validation = rng.random() < validation_fraction
                target = validation_out if is_validation else train_out
                document_ids.tofile(target)

                if is_validation:
                    documents_validation += 1
                    tokens_validation += int(document_ids.size)
                else:
                    documents_train += 1
                    tokens_train += int(document_ids.size)

                total_documents = documents_train + documents_validation
                if total_documents % 1000 == 0:
                    elapsed = max(time.time() - start_time, 1e-6)
                    total_tokens = tokens_train + tokens_validation
                    rate = total_tokens / elapsed
                    print(
                        f"\rTokenized {total_documents:,} documents | "
                        f"{total_tokens:,} subword tokens | {rate:,.0f} tokens/s",
                        end="", flush=True,
                    )

        if documents_train == 0 or documents_validation == 0:
            raise ValueError(
                "The document-level split produced an empty training or validation set. "
                "Use more documents or adjust --validation_fraction."
            )
        if tokens_train < 100 or tokens_validation < 100:
            raise ValueError(
                "The tokenized train/validation split is unexpectedly small.")

        os.replace(train_tmp, train_cache)
        os.replace(validation_tmp, validation_cache)
    except Exception:
        train_tmp.unlink(missing_ok=True)
        validation_tmp.unlink(missing_ok=True)
        raise

    elapsed = max(time.time() - start_time, 1e-6)
    print()
    print(
        f"Token cache complete in {elapsed / 60:.1f} minutes. "
        f"Training: {documents_train:,} docs / {tokens_train:,} tokens; "
        f"validation: {documents_validation:,} docs / {tokens_validation:,} tokens; "
        f"skipped: {skipped:,}."
    )
    print(f"Training cache: {train_cache}")
    print(f"Validation cache: {validation_cache}")
    return tokens_train, tokens_validation


def load_token_memmaps(
    train_cache: Path, validation_cache: Path
) -> tuple[np.memmap, np.memmap]:
    for path in (train_cache, validation_cache):
        if not path.exists():
            raise FileNotFoundError(f"Token cache not found: {path}")
        if path.stat().st_size % np.dtype(CACHE_DTYPE).itemsize != 0:
            raise ValueError(f"Token cache has an invalid byte size: {path}")
    train_tokens = np.memmap(train_cache, dtype=CACHE_DTYPE, mode="r")
    validation_tokens = np.memmap(
        validation_cache, dtype=CACHE_DTYPE, mode="r")
    return train_tokens, validation_tokens


# ---------------------------------------------------------------------------
# Llama-style model components: RMSNorm, RoPE, GQA, SwiGLU
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return normalized * self.weight.to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension.")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2,
                      dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, sequence_length: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            sequence_length, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inv_freq.to(device=device))
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        cos = embedding.cos()[None, None, :, :].to(dtype=dtype)
        sin = embedding.sin()[None, None, :, :].to(dtype=dtype)
        return cos, sin


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.dim % config.n_heads != 0:
            raise ValueError(
                "Model dimension must be divisible by the number of heads.")
        if config.n_heads % config.n_kv_heads != 0:
            raise ValueError(
                "n_heads must be divisible by n_kv_heads for GQA.")

        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.dim // config.n_heads
        self.groups = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(
            config.dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(
            config.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, config.dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, config.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape
        q = self.q_proj(x).view(
            batch_size, sequence_length, self.n_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(x).view(
            batch_size, sequence_length, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            batch_size, sequence_length, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        cos, sin = self.rope(sequence_length, x.device, q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        dropout_p = self.dropout if self.training else 0.0
        if hasattr(F, "scaled_dot_product_attention"):
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / \
                math.sqrt(self.head_dim)
            causal_mask = torch.ones(
                sequence_length, sequence_length, device=x.device, dtype=torch.bool
            ).tril()
            scores = scores.masked_fill(
                ~causal_mask, torch.finfo(scores.dtype).min)
            probabilities = F.softmax(
                scores.float(), dim=-1).to(dtype=scores.dtype)
            if dropout_p:
                probabilities = F.dropout(
                    probabilities, p=dropout_p, training=True)
            output = torch.matmul(probabilities, v)

        output = output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.n_heads * self.head_dim
        )
        return self.o_proj(output)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.down_proj = nn.Linear(config.hidden_dim, config.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.dim, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.dim, config.rms_norm_eps)
        self.feed_forward = SwiGLU(config)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.residual_dropout(self.attention(self.attention_norm(x)))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class ScientificShaun(nn.Module):
    """Decoder-only Llama-style language model with tied input/output embeddings."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.dim, config.rms_norm_eps)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self, token_ids: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, sequence_length = token_ids.shape
        if sequence_length > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds configured context "
                f"length {self.config.max_seq_len}."
            )

        x = self.embedding_dropout(self.tok_embeddings(token_ids))
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = F.linear(x, self.tok_embeddings.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )
        return logits, loss


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but CUDA is unavailable. Install a CUDA-enabled "
                "PyTorch build and check the GPU driver."
            )
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(
    model: nn.Module, learning_rate: float, weight_decay: float, device: torch.device
) -> torch.optim.Optimizer:
    decay_parameters: list[nn.Parameter] = []
    no_decay_parameters: list[nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim >= 2:
            decay_parameters.append(parameter)
        else:
            no_decay_parameters.append(parameter)

    groups = [
        {"params": decay_parameters, "weight_decay": weight_decay},
        {"params": no_decay_parameters, "weight_decay": 0.0},
    ]
    try:
        return torch.optim.AdamW(
            groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8,
            fused=(device.type == "cuda"),
        )
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)


def get_learning_rate(
    step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return min_lr
    progress = min(1.0, max(0.0, (step - warmup_steps) /
                   (total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (base_lr - min_lr)


def sample_batch(
    tokens: np.memmap,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    last_start = len(tokens) - sequence_length - 1
    if last_start <= 0:
        raise ValueError(
            f"Split has {len(tokens):,} tokens, too few for context length {sequence_length}."
        )
    starts = np.random.randint(
        0, last_start + 1, size=batch_size, dtype=np.int64)
    x_array = np.stack([tokens[s:s + sequence_length] for s in starts]).astype(
        np.int64, copy=False
    )
    y_array = np.stack([tokens[s + 1:s + sequence_length + 1] for s in starts]).astype(
        np.int64, copy=False
    )
    x = torch.from_numpy(x_array).to(
        device=device, dtype=torch.long, non_blocking=True)
    y = torch.from_numpy(y_array).to(
        device=device, dtype=torch.long, non_blocking=True)
    return x, y


def autocast_context(device: torch.device, enabled: bool, dtype: torch.dtype):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


@torch.no_grad()
def estimate_loss(
    model: ScientificShaun,
    train_tokens: np.memmap,
    validation_tokens: np.memmap,
    batch_size: int,
    sequence_length: int,
    eval_batches: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    for split_name, tokens in (
        ("train", train_tokens), ("validation", validation_tokens)
    ):
        losses: list[float] = []
        for _ in range(eval_batches):
            x, y = sample_batch(tokens, batch_size, sequence_length, device)
            with autocast_context(device, amp_enabled, amp_dtype):
                _, loss = model(x, y)
            if loss is None:
                raise RuntimeError(
                    "Model did not return a loss during evaluation.")
            losses.append(float(loss.item()))
        results[split_name] = float(np.mean(losses))
    model.train(was_training)
    return results


def load_torch_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Invalid checkpoint format: {path}")
    return checkpoint


def save_checkpoint(
    path: Path,
    model: ScientificShaun,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    step: int,
    best_validation_loss: float,
    no_improvement_evaluations: int,
    config: ModelConfig,
    args: argparse.Namespace,
    tokenizer_proto: bytes,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else {},
        "step": step,
        "best_validation_loss": best_validation_loss,
        "no_improvement_evaluations": no_improvement_evaluations,
        "model_config": asdict(config),
        "training_args": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "context_length": config.max_seq_len,
            "learning_rate": args.learning_rate,
            "min_learning_rate": args.min_learning_rate,
            "weight_decay": args.weight_decay,
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
        },
        "tokenizer_type": "sentencepiece-bpe",
        "tokenizer_model_proto": tokenizer_proto,
    }
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def train(args: argparse.Namespace) -> None:
    data_path = Path(args.data).expanduser()
    if not data_path.is_absolute() and not data_path.exists():
        beside_script = Path(__file__).resolve().parent / data_path
        if beside_script.exists():
            data_path = beside_script
    data_path = data_path.resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    output_dir = Path(args.out_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_dir / "tokenizer.model"

    device = choose_device(args.device)
    set_random_seed(args.seed)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Dataset: {data_path}")

    last_checkpoint = output_dir / "last.pt"
    resume_checkpoint: Optional[dict[str, Any]] = None
    resume_value = str(args.resume).strip()
    resume_path: Optional[Path] = None
    if resume_value.lower() != "none":
        resume_path = last_checkpoint if resume_value.lower() == "auto" else Path(resume_value)
        if not resume_path.is_absolute():
            resume_path = resume_path.resolve()
        if resume_path.exists():
            print(f"Resuming from: {resume_path}")
            resume_checkpoint = load_torch_checkpoint(resume_path, device)
            if resume_checkpoint.get("tokenizer_type") != "sentencepiece-bpe":
                raise ValueError(
                    "The selected checkpoint uses a different tokenizer. Start in a new "
                    "--out_dir or use a matching SentencePiece checkpoint."
                )

    if args.retrain_tokenizer and resume_checkpoint is not None:
        raise ValueError(
            "--retrain_tokenizer cannot be combined with a resumable checkpoint. "
            "Use --resume none and preferably a new --out_dir."
        )

    # If the tokenizer file was not copied with a checkpoint, restore it from
    # the checkpoint's embedded model instead of training a different tokenizer.
    if not tokenizer_path.exists() and resume_checkpoint is not None:
        embedded_proto = resume_checkpoint.get("tokenizer_model_proto")
        if embedded_proto:
            tokenizer_path.write_bytes(embedded_proto)

    tokenizer = train_tokenizer(
        data_path=data_path,
        tokenizer_path=tokenizer_path,
        vocab_size=args.vocab_size,
        threads=args.tokenizer_threads,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        force=args.retrain_tokenizer,
    )
    if tokenizer.vocab_size != DEFAULT_CONFIG.vocab_size:
        print(f"Tokenizer vocabulary size: {tokenizer.vocab_size:,}")

    if resume_checkpoint is not None:
        saved_proto = resume_checkpoint.get("tokenizer_model_proto")
        if saved_proto and saved_proto != tokenizer.serialized_model():
            raise ValueError(
                "The tokenizer model differs from the checkpoint. Do not resume with "
                "a newly trained tokenizer; restore the original tokenizer.model."
            )
        saved_args = resume_checkpoint.get("training_args", {})
        saved_fraction = saved_args.get("validation_fraction")
        if saved_fraction is not None and abs(float(saved_fraction) - args.validation_fraction) > 1e-12:
            raise ValueError(
                "--validation_fraction must match the checkpoint when resuming, "
                "so the document-level validation split remains unchanged."
            )
        saved_seed = saved_args.get("seed")
        if saved_seed is not None and int(saved_seed) != args.seed:
            raise ValueError(
                "--seed must match the checkpoint when resuming, so the document-level "
                "train/validation split stays unchanged."
            )

    train_cache, validation_cache = cache_paths(
        data_path, output_dir, tokenizer_path, args.validation_fraction, args.seed
    )
    force_cache = args.rebuild_cache or args.retrain_tokenizer
    build_token_caches(
        data_path, train_cache, validation_cache, tokenizer,
        args.validation_fraction, args.seed, force=force_cache,
    )
    train_tokens, validation_tokens = load_token_memmaps(
        train_cache, validation_cache)

    if resume_checkpoint is not None:
        config = ModelConfig(
            **resume_checkpoint.get("model_config", asdict(DEFAULT_CONFIG)))
        if config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                "Checkpoint vocabulary size does not match tokenizer vocabulary size.")
        if config.max_seq_len != args.context_length:
            print(
                f"Using checkpoint context length {config.max_seq_len}; "
                f"--context_length={args.context_length} is ignored when resuming."
            )
    else:
        config = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            max_seq_len=args.context_length,
        )

    if len(train_tokens) <= config.max_seq_len + 1:
        raise ValueError(
            "Training split is too small for the selected context length.")
    if len(validation_tokens) <= config.max_seq_len + 1:
        raise ValueError(
            "Validation split is too small for the selected context length.")

    model = ScientificShaun(config).to(device)
    parameter_count = model.parameter_count()
    print(
        f"Model Parameters: {parameter_count:,} ({parameter_count / 1_000_000:.3f}M)")
    print(f"Training subword tokens: {len(train_tokens):,}")
    print(f"Validation subword tokens: {len(validation_tokens):,}")
    print(
        f"Context Length: {config.max_seq_len} subword tokens | Batch Size: {args.batch_size}")
    print(
        f"Steps: {args.steps:,} | Tokens per optimizer step: {args.batch_size * config.max_seq_len:,}")

    optimizer = make_optimizer(
        model, args.learning_rate, args.weight_decay, device)
    start_step = 0
    best_validation_loss = float("inf")
    no_improvement_evaluations = 0

    scaler_enabled = device.type == "cuda" and not args.no_amp
    amp_enabled = scaler_enabled
    amp_dtype = (
        torch.bfloat16
        if amp_enabled and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(
            amp_enabled and amp_dtype == torch.float16))
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(
            enabled=(amp_enabled and amp_dtype == torch.float16))

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model"])
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        if "scaler" in resume_checkpoint and resume_checkpoint["scaler"]:
            try:
                scaler.load_state_dict(resume_checkpoint["scaler"])
            except (ValueError, RuntimeError):
                print(
                    "Note: AMP scaler state could not be restored; using a fresh scaler.")
        start_step = int(resume_checkpoint.get("step", 0))
        best_validation_loss = float(
            resume_checkpoint.get("best_validation_loss", float("inf"))
        )
        no_improvement_evaluations = int(
            resume_checkpoint.get("no_improvement_evaluations", 0)
        )

    print(
        f"Mixed Precision: {'on (' + str(amp_dtype) + ')' if amp_enabled else 'off'}")
    print(
        f"Validation split: whole documents, approximately "
        f"{args.validation_fraction * 100:.2f}% by document count."
    )
    if device.type == "cpu":
        print("Note: CPU training is supported; CUDA is recommended for practical speed.")

    if start_step >= args.steps:
        print(
            f"Checkpoint step ({start_step}) is already at or beyond --steps ({args.steps}). "
            "Increase --steps to continue training."
        )
        return

    model.train()
    overall_start = time.time()
    stopped_early = False
    tokenizer_proto = tokenizer.serialized_model()

    for step in range(start_step, args.steps):
        learning_rate = get_learning_rate(
            step, args.steps, args.learning_rate, args.min_learning_rate, args.warmup_steps
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        x, y = sample_batch(
            train_tokens, args.batch_size, config.max_seq_len, device
        )
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, amp_enabled, amp_dtype):
            _, loss = model(x, y)
        if loss is None or not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at step {step + 1}: {loss}"
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        completed_step = step + 1
        should_evaluate = (
            step == start_step
            or completed_step % args.eval_interval == 0
            or completed_step == args.steps
        )

        if should_evaluate:
            losses = estimate_loss(
                model, train_tokens, validation_tokens,
                args.batch_size, config.max_seq_len, args.eval_batches,
                device, amp_enabled, amp_dtype,
            )
            train_loss = losses["train"]
            validation_loss = losses["validation"]
            elapsed = time.time() - overall_start
            print(
                f"Step {completed_step:>7,}/{args.steps:,} | "
                f"Train Loss {train_loss:.4f} | Validation Loss {validation_loss:.4f} | "
                f"LR {learning_rate:.2e} | Elapsed {elapsed / 60:.1f} min"
            )

            improved = validation_loss < (
                best_validation_loss - args.min_delta)
            if improved:
                best_validation_loss = validation_loss
                no_improvement_evaluations = 0
                save_checkpoint(
                    output_dir / "best.pt", model, optimizer, scaler,
                    completed_step, best_validation_loss,
                    no_improvement_evaluations, config, args, tokenizer_proto,
                )
                print(f"  Saved best checkpoint: {output_dir / 'best.pt'}")
            else:
                no_improvement_evaluations += 1
                if args.early_stopping_patience > 0:
                    print(
                        f"  No validation improvement: "
                        f"{no_improvement_evaluations}/{args.early_stopping_patience} evaluations."
                    )
                else:
                    print("  No validation improvement; early stopping is disabled.")

        if (completed_step % args.save_interval == 0
                or completed_step == args.steps or should_evaluate):
            save_checkpoint(
                last_checkpoint, model, optimizer, scaler,
                completed_step, best_validation_loss,
                no_improvement_evaluations, config, args, tokenizer_proto,
            )
            print(f"  Saved resumable checkpoint: {last_checkpoint}")

        if should_evaluate and args.early_stopping_patience > 0:
            if no_improvement_evaluations >= args.early_stopping_patience:
                stopped_early = True
                save_checkpoint(
                    last_checkpoint, model, optimizer, scaler,
                    completed_step, best_validation_loss,
                    no_improvement_evaluations, config, args, tokenizer_proto,
                )
                print(
                    f"Early stopping: validation loss did not improve for "
                    f"{args.early_stopping_patience} evaluations."
                )
                break

    print("Training finished." if not stopped_early else "Training stopped early.")
    if math.isfinite(best_validation_loss):
        print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Best model checkpoint: {output_dir / 'best.pt'}")
    print(f"Latest resumable checkpoint: {last_checkpoint}")


# ---------------------------------------------------------------------------
# Text generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train the model first."
        )

    device = choose_device(args.device)
    checkpoint = load_torch_checkpoint(checkpoint_path, device)
    if checkpoint.get("tokenizer_type") != "sentencepiece-bpe":
        raise ValueError(
            "This checkpoint is not a ScientificShaun SentencePiece checkpoint. "
            "Use a checkpoint produced by ScientificShaun_Final.py."
        )
    proto = checkpoint.get("tokenizer_model_proto")
    if not proto:
        raise ValueError("Checkpoint does not contain its tokenizer model.")
    tokenizer = ScientificTokenizer.from_proto(proto)

    config = ModelConfig(
        **checkpoint.get("model_config", asdict(DEFAULT_CONFIG)))
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            "Checkpoint model vocabulary does not match embedded tokenizer.")

    model = ScientificShaun(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(
        f"Loaded ScientificShaun ({model.parameter_count() / 1_000_000:.3f}M parameters) "
        f"on {device}."
    )

    if args.topic:
        prompt = f"Title: {args.topic}\n\nAbstract: "
    elif args.prompt is not None:
        prompt = args.prompt
    else:
        prompt = "Abstract: "

    prompt_ids = [tokenizer.bos_id] + tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]
    if len(prompt_ids) > config.max_seq_len:
        prompt_ids = prompt_ids[-config.max_seq_len:]

    generated = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    amp_enabled = device.type == "cuda" and not args.no_amp
    amp_dtype = (
        torch.bfloat16
        if amp_enabled and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    generated_count = 0

    for _ in range(args.max_new_tokens):
        context = generated[:, -config.max_seq_len:]
        with autocast_context(device, amp_enabled, amp_dtype):
            logits, _ = model(context)
        next_logits = logits[:, -1, :].float()

        if args.temperature <= 0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / args.temperature
            if args.top_k > 0:
                k = min(args.top_k, next_logits.size(-1))
                top_values, _ = torch.topk(next_logits, k)
                cutoff = top_values[:, [-1]]
                next_logits = next_logits.masked_fill(
                    next_logits < cutoff, float("-inf"))
            if 0.0 < args.top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    next_logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative_probs > args.top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(
                    remove, float("-inf"))
                filtered_logits = torch.full_like(next_logits, float("-inf"))
                next_logits = filtered_logits.scatter(
                    1, sorted_indices, sorted_logits)
            probabilities = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

        token_id = int(next_token.item())
        generated = torch.cat((generated, next_token), dim=1)
        if token_id == tokenizer.eos_id:
            break
        generated_count += 1

    new_tokens = generated[0, len(prompt_ids):].tolist()
    output_text = tokenizer.decode(prompt_ids[1:] + new_tokens)
    print("\n" + "=" * 80)
    print(output_text)
    print("=" * 80)
    print(f"Generated {generated_count} subword tokens.")


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or generate with ScientificShaun, a compact Llama-style scientific text model."
    )
    parser.add_argument(
        "mode", nargs="?", choices=("train", "generate"), default="train",
        help="Choose 'train' (default) or 'generate'.",
    )
    parser.add_argument(
        "--data", default="arxiv-papers-0000.json",
        help="Extracted Common Pile JSON/JSONL shard; .json.gz is also supported.",
    )
    parser.add_argument(
        "--out_dir", default="scientificshaun_final_checkpoints",
        help="Directory for tokenizer, token caches and checkpoints.",
    )
    parser.add_argument(
        "--checkpoint", default="scientificshaun_final_checkpoints/best.pt",
        help="Checkpoint to load in generate mode.",
    )
    parser.add_argument("--prompt", default=None,
                        help="Text prefix to continue in generate mode.")
    parser.add_argument("--topic", default=None,
                        help="Topic for research-style paragraph generation.")
    parser.add_argument("--max_new_tokens", type=int, default=320,
                        help="Maximum number of generated subword tokens.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable CUDA mixed precision.")

    # Training settings
    parser.add_argument("--steps", type=int, default=20_000,
                        help="Total optimizer steps.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--context_length", type=int, default=2048)
    parser.add_argument("--vocab_size", type=int, default=16_000)
    parser.add_argument("--tokenizer_threads", type=int,
                        default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--min_learning_rate", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--validation_fraction", type=float, default=0.02)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_batches", type=int, default=20)
    parser.add_argument("--save_interval", type=int, default=250)
    parser.add_argument("--early_stopping_patience", type=int, default=10,
                        help="Stop after this many evaluations without validation improvement; 0 disables it.")
    parser.add_argument("--min_delta", type=float, default=0.001,
                        help="Minimum validation-loss decrease counted as improvement.")
    parser.add_argument("--resume", default="auto",
                        help="'auto' resumes out_dir/last.pt; 'none' starts fresh; or provide a checkpoint path.")
    parser.add_argument("--rebuild_cache", action="store_true",
                        help="Rebuild the token caches from the dataset.")
    parser.add_argument("--retrain_tokenizer", action="store_true",
                        help="Train a new SentencePiece tokenizer and rebuild caches. Old checkpoints will not match.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, cuda:0, or mps.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "train":
        if args.steps <= 0 or args.batch_size <= 0 or args.context_length <= 0:
            parser.error(
                "--steps, --batch_size and --context_length must be positive.")
        if args.vocab_size < 512 or args.vocab_size > 65_535:
            parser.error("--vocab_size must be between 512 and 65535.")
        if args.tokenizer_threads <= 0:
            parser.error("--tokenizer_threads must be positive.")
        if args.eval_interval <= 0 or args.save_interval <= 0 or args.eval_batches <= 0:
            parser.error(
                "--eval_interval, --save_interval and --eval_batches must be positive.")
        if args.early_stopping_patience < 0 or args.min_delta < 0:
            parser.error(
                "--early_stopping_patience and --min_delta cannot be negative.")
        if not (0.0 < args.validation_fraction < 0.5):
            parser.error("--validation_fraction must be between 0 and 0.5.")
        if args.learning_rate <= 0 or args.min_learning_rate < 0:
            parser.error(
                "Learning-rate values must be positive (minimum may be zero).")
        if args.min_learning_rate > args.learning_rate:
            parser.error("--min_learning_rate cannot exceed --learning_rate.")
        if args.grad_clip <= 0:
            parser.error("--grad_clip must be positive.")
        train(args)
    else:
        if args.max_new_tokens < 0:
            parser.error("--max_new_tokens cannot be negative.")
        if args.temperature < 0:
            parser.error("--temperature cannot be negative.")
        if args.top_k < 0:
            parser.error("--top_k cannot be negative.")
        if not (0.0 <= args.top_p <= 1.0):
            parser.error("--top_p must be between 0 and 1.")
        generate(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Resume from the latest saved checkpoint with --resume auto.")
        sys.exit(130)
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise
