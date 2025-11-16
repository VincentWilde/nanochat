# Tutorial Tecnico: nanochat - Un ChatGPT Completo in Codice Minimale

## Indice

1. [Introduzione](#capitolo-1-introduzione)
2. [Architettura del Progetto](#capitolo-2-architettura-del-progetto)
3. [Il Tokenizer](#capitolo-3-il-tokenizer)
4. [Il Modello GPT](#capitolo-4-il-modello-gpt)
5. [Pipeline di Training](#capitolo-5-pipeline-di-training)
6. [Dataloader e Gestione Dati](#capitolo-6-dataloader-e-gestione-dati)
7. [Sistema di Inferenza](#capitolo-7-sistema-di-inferenza)
8. [Valutazione e Metriche](#capitolo-8-valutazione-e-metriche)
9. [Interfacce Utente](#capitolo-9-interfacce-utente)
10. [Deployment e Ottimizzazioni](#capitolo-10-deployment-e-ottimizzazioni)

---

## Capitolo 1: Introduzione

### 1.1 Cos'è nanochat?

**nanochat** è un'implementazione full-stack di un modello linguistico simile a ChatGPT, progettato per essere:
- **Minimale**: ~5.850 righe di Python in 44 file
- **Economico**: Allenabile per ~$100 su un singolo nodo 8xH100
- **Veloce**: Training completo in ~4 ore
- **Educativo**: Codice leggibile e "massimamente forkabile"

È il progetto capstone del corso LLM101n di Andrej Karpathy presso Eureka Labs.

### 1.2 Obiettivi del Progetto

Il progetto dimostra come costruire un clone completo di ChatGPT con:
- 9 token speciali per formattazione chat e tool use
- Supporto per conversazioni multi-turno
- Capacità di usare strumenti (es. calcolatrice)
- Training su 100B token (FineWeb-Edu)
- Valutazione su benchmark standard (MMLU, ARC, GSM8K, HumanEval)

### 1.3 Requisiti di Sistema

**Hardware Consigliato:**
- 8x NVIDIA H100 (80GB VRAM ciascuna) per training completo
- 1x GPU con 16GB+ VRAM per inferenza
- 1TB+ storage per dataset completo

**Software:**
- Python 3.10+
- PyTorch 2.8+ con CUDA 12.8
- Rust/Cargo (per tokenizer)
- UV package manager (opzionale ma consigliato)

### 1.4 Struttura delle Directory

```
nanochat/
├── nanochat/              # Core del progetto
│   ├── gpt.py            # Architettura del modello
│   ├── engine.py         # Motore di inferenza
│   ├── dataloader.py     # Caricamento dati
│   ├── dataset.py        # Gestione dataset
│   ├── checkpoint_manager.py  # Salvataggio/caricamento modelli
│   ├── muon.py           # Optimizer Muon
│   ├── configurator.py   # Sistema di configurazione
│   └── tasks/            # Task di valutazione
├── rustbpe/              # Tokenizer BPE in Rust
├── scripts/              # Script di training e valutazione
│   ├── tok_train.py      # Training tokenizer
│   ├── base_train.py     # Pretraining
│   ├── mid_train.py      # Midtraining
│   ├── chat_sft.py       # Supervised finetuning
│   ├── chat_rl.py        # Reinforcement learning
│   ├── chat_cli.py       # Interfaccia CLI
│   └── chat_web.py       # Web UI
├── speedrun.sh           # Pipeline completa
└── webui/                # File statici per Web UI
```

---

## Capitolo 2: Architettura del Progetto

### 2.1 Panoramica dell'Architettura

nanochat segue un'architettura modulare a pipeline:

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE                         │
│                                                              │
│  Tokenizer → Base → Mid → SFT → RL (opzionale)             │
│    (BPE)   (Pretrain) (Conv) (Chat)  (REINFORCE)           │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                    INFERENCE & SERVING                        │
│                                                              │
│         CLI Interface          Web UI (FastAPI)              │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Layer Principali

#### A. Model Layer (`nanochat/gpt.py`)

Il cuore del sistema è il modello GPT con architettura moderna:

**Caratteristiche Chiave:**
- **Rotary Embeddings (RoPE)**: Invece di positional embeddings appresi
- **QK Normalization**: Per stabilità del training
- **Untied Weights**: Embedding e unembedding separati
- **ReLU²**: Activation function nel MLP
- **Multi-Query Attention (MQA)**: Per inferenza efficiente
- **RMSNorm**: Senza parametri appresi
- **No Bias**: Nelle layer lineari

#### B. Training Infrastructure

1. **Engine (`engine.py`)**:
   - KV caching per inferenza veloce
   - Generazione batch
   - Streaming di token

2. **DataLoader (`dataloader.py`)**:
   - Streaming da file parquet
   - Buffer circolare (deque)
   - Supporto multi-worker

3. **Checkpoint Manager (`checkpoint_manager.py`)**:
   - Salvataggio/caricamento modelli
   - Metadata tracking
   - Git state capture

#### C. Data & Tasks Layer

1. **Dataset (`dataset.py`)**:
   - Download automatico di FineWeb-Edu
   - Gestione di 1822 shards (~100GB ciascuno)
   - Caching locale

2. **Tasks (`tasks/`)**:
   - MMLU: Multiple choice Q&A
   - ARC: Science questions
   - GSM8K: Math reasoning
   - HumanEval: Code generation
   - SmolTalk: Conversazioni

### 2.3 Flusso dei Dati

```
Raw Text (FineWeb-Edu)
       ↓
Tokenizer (BPE)
       ↓
Parquet Files (tokenized)
       ↓
DataLoader (streaming)
       ↓
GPT Model (forward pass)
       ↓
Loss Computation
       ↓
Backpropagation
       ↓
Dual Optimizers (Muon + AdamW)
       ↓
Checkpoint Save
```

### 2.4 Filosofia di Design

**"Poor Man's Configurator"**:
- Nessun config file YAML/JSON
- Hyperparameter come variabili globali
- Override via command-line

Esempio:
```python
# Defaults
depth = 20
device_batch_size = 32

# Override: python script.py --depth=26 --device_batch_size=16
exec(open('nanochat/configurator.py').read())
```

**Vantaggi:**
- Codice più leggibile
- Facile debugging
- Massima trasparenza

---

## Capitolo 3: Il Tokenizer

### 3.1 Perché un Tokenizer Custom?

nanochat implementa un tokenizer BPE (Byte Pair Encoding) in Rust per:
- **Performance**: Rust è ~100x più veloce di Python puro
- **Controllo**: Definizione precisa dei token speciali
- **Compatibilità**: Stile GPT-4 con 9 token speciali

### 3.2 Architettura del Tokenizer

#### File Principali

```
rustbpe/
├── src/
│   └── lib.rs           # Implementazione BPE in Rust
├── Cargo.toml           # Dipendenze Rust
└── (binding Python via PyO3)
```

#### Token Speciali (9 totali)

```python
SPECIAL_TOKENS = {
    '<|endoftext|>': 65536,      # Fine del documento
    '<|user|>': 65537,           # Inizio messaggio utente
    '<|assistant|>': 65538,      # Inizio risposta assistente
    '<|system|>': 65539,         # Messaggio di sistema
    '<|end|>': 65540,            # Fine messaggio
    '<|python|>': 65541,         # Inizio blocco Python
    '<|end_python|>': 65542,     # Fine blocco Python
    '<|output|>': 65543,         # Output dello strumento
    '<|end_output|>': 65544,     # Fine output
}
```

**Totale vocab size**: 65,536 (base) + 9 (speciali) = 65,545 token

### 3.3 Training del Tokenizer

#### Script: `scripts/tok_train.py`

**Processo:**
1. Carica ~2 miliardi di caratteri da FineWeb-Edu
2. Esegue BPE merge iterativamente
3. Raggiunge vocab_size = 65,536 (2^16)
4. Salva in formato tiktoken

**Comando:**
```bash
python scripts/tok_train.py \
    --vocab_size=65536 \
    --data_root=data \
    --out_path=data/nanochat_tok.model
```

**Hyperparameter:**
- `vocab_size`: 65,536 (default)
- `chars_to_consume`: 2,000,000,000
- Tempo: ~10-15 minuti su CPU moderna

### 3.4 Utilizzo del Tokenizer

#### Encoding

```python
from nanochat import Tokenizer

tok = Tokenizer()
text = "Hello, world!"
tokens = tok.encode(text)
# Output: [9906, 11, 995, 0]
```

#### Decoding

```python
decoded = tok.decode(tokens)
# Output: "Hello, world!"
```

#### Rendering Conversazioni

```python
conversation = [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"}
]

tokens = tok.render_conversation(conversation)
# Output: [65537, ..., 65540, 65538, ..., 65540]
#         ^user^          ^end^  ^asst^    ^end^
```

### 3.5 Valutazione del Tokenizer

#### Compression Ratio

Il tokenizer viene valutato sulla sua capacità di compressione:

```bash
python scripts/tok_eval.py
```

**Metriche:**
- **Chars per token**: ~3.8-4.2 (ideale: >4.0)
- **Bits per char**: ~2.1-2.3 (più basso = migliore)

**Confronto:**
- GPT-4: ~4.1 chars/token
- nanochat: ~4.0 chars/token (comparabile!)

### 3.6 Integrazione con tiktoken

Per inferenza veloce, nanochat usa tiktoken (implementazione C):

```python
import tiktoken

# Carica tokenizer nanochat
encoding = tiktoken.get_encoding("nanochat")

# Uso identico a Rust BPE
tokens = encoding.encode("Hello!")
text = encoding.decode(tokens)
```

**Vantaggi tiktoken:**
- 10-100x più veloce per inferenza
- Parallelizzazione automatica
- Utilizzato in produzione da OpenAI

---

## Capitolo 4: Il Modello GPT

### 4.1 Architettura Generale

Il file `nanochat/gpt.py` implementa un Transformer decoder-only moderno:

```python
class GPT(nn.Module):
    def __init__(self, config):
        # Embeddings
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.depth)
        ])

        # Output
        self.norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
```

### 4.2 Componenti Principali

#### A. RMSNorm (Root Mean Square Normalization)

Sostituto più efficiente di LayerNorm:

```python
class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.eps = 1e-5
        # NO learnable parameters!

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms
```

**Vantaggi:**
- Più veloce (no mean subtraction)
- Meno parametri
- Stessa stabilità di LayerNorm

#### B. Rotary Positional Embeddings (RoPE)

Invece di positional embeddings appresi:

```python
def apply_rope(q, k, freqs_cis):
    # Convert to complex numbers
    q_complex = torch.view_as_complex(q.reshape(*q.shape[:-1], -1, 2))
    k_complex = torch.view_as_complex(k.reshape(*k.shape[:-1], -1, 2))

    # Rotate in complex plane
    q_rotated = q_complex * freqs_cis
    k_rotated = k_complex * freqs_cis

    # Convert back
    return torch.view_as_real(q_rotated).flatten(-2), \
           torch.view_as_real(k_rotated).flatten(-2)
```

**Vantaggi:**
- Generalizza meglio a sequenze più lunghe
- No parametri da apprendere
- Migliore per estensione del context

#### C. Multi-Query Attention (MQA)

Riduce memoria e computation durante inferenza:

```python
class Attention(nn.Module):
    def __init__(self, config):
        self.n_heads = config.n_heads
        self.head_dim = config.dim // config.n_heads

        # Query: n_heads proiezioni
        self.wq = nn.Linear(config.dim, config.dim, bias=False)

        # Key/Value: SINGLE proiezione (MQA!)
        self.wk = nn.Linear(config.dim, self.head_dim, bias=False)
        self.wv = nn.Linear(config.dim, self.head_dim, bias=False)

        # QK Normalization
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
```

**Differenza da Multi-Head Attention:**
- **MHA**: K e V hanno n_heads proiezioni
- **MQA**: K e V hanno 1 sola proiezione (condivisa tra heads)
- **Risparmio memoria**: ~4x meno KV cache

#### D. Feed-Forward Network con ReLU²

```python
class FeedForward(nn.Module):
    def __init__(self, config):
        hidden_dim = int(config.dim * config.mlp_ratio)

        self.w1 = nn.Linear(config.dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, config.dim, bias=False)

    def forward(self, x):
        # ReLU² activation
        h = F.relu(self.w1(x))
        h = h * h  # Square!
        return self.w2(h)
```

**ReLU² vs GELU/SwiGLU:**
- Più semplice
- Sorprendentemente competitivo
- Computazionalmente efficiente

### 4.3 TransformerBlock Completo

```python
class TransformerBlock(nn.Module):
    def __init__(self, config):
        self.attention = Attention(config)
        self.feed_forward = FeedForward(config)
        self.attention_norm = RMSNorm(config.dim)
        self.ffn_norm = RMSNorm(config.dim)

    def forward(self, x, freqs_cis, mask=None):
        # Pre-norm architecture
        h = x + self.attention(self.attention_norm(x), freqs_cis, mask)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out
```

**Pre-Norm vs Post-Norm:**
- Pre-norm: Più stabile, usato qui
- Post-norm: Originale Transformer paper

### 4.4 Configurazioni del Modello

nanochat supporta diversi size model (tag `d<numero>`):

```python
MODEL_CONFIGS = {
    'd12': {'depth': 12, 'dim': 768, 'n_heads': 12},   # ~125M params
    'd20': {'depth': 20, 'dim': 1024, 'n_heads': 16},  # ~561M params
    'd26': {'depth': 26, 'dim': 1280, 'n_heads': 20},  # ~1.1B params
    'd32': {'depth': 32, 'dim': 1536, 'n_heads': 24},  # ~2.0B params
}
```

**Scelta del Modello:**
- `d12`: Esperimenti rapidi, laptop
- `d20`: Default per speedrun.sh (561M)
- `d26`: Migliori performance, più costoso
- `d32`: Massima capacità

### 4.5 Forward Pass

```python
def forward(self, tokens, targets=None):
    B, T = tokens.shape

    # Embed tokens
    h = self.tok_embeddings(tokens)  # (B, T, dim)

    # Compute RoPE frequencies
    freqs_cis = self.compute_freqs_cis(T)

    # Apply transformer blocks
    for layer in self.layers:
        h = layer(h, freqs_cis)

    # Output projection
    h = self.norm(h)
    logits = self.lm_head(h)  # (B, T, vocab_size)

    # Logits softcapping
    logits = 15.0 * torch.tanh(logits / 15.0)

    # Compute loss if training
    if targets is not None:
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-1
        )
        return logits, loss

    return logits
```

### 4.6 Logits Softcapping

Tecnica moderna per stabilizzare il training:

```python
logits = cap * torch.tanh(logits / cap)
```

**Effetto:**
- Limita logits a range [-15, +15]
- Prevede overflow in exp()
- Usato da Google Gemini

### 4.7 Parameter Count

Per il modello default `d20`:

```
Token Embeddings:     65,545 × 1,024 = 67,117,760
Transformer Blocks:   20 × ~27M      = 540,000,000
LM Head:             65,545 × 1,024 = 67,117,760
────────────────────────────────────────────────
Total:                                ~561M params
```

**Distribuzione:**
- Embeddings: ~24%
- Transformer: ~76%

---

## Capitolo 5: Pipeline di Training

### 5.1 Panoramica della Pipeline

nanochat usa una pipeline di training multi-stage ispirata a ChatGPT:

```
Stage 1: Tokenizer Training    (~15 min)
    ↓
Stage 2: Base Pretraining      (~3 hours)
    ↓
Stage 3: Midtraining           (~30 min)
    ↓
Stage 4: Supervised Finetuning (~15 min)
    ↓
Stage 5: RL (opzionale)        (~20 min)
```

**Tempo totale:** ~4 ore su 8xH100

### 5.2 Stage 1: Tokenizer Training

#### Script: `scripts/tok_train.py`

**Obiettivo:** Creare un tokenizer BPE ottimizzato per il dominio

**Hyperparameter:**
```python
vocab_size = 65536           # 2^16 token
chars_to_consume = 2_000_000_000  # 2B caratteri
```

**Dataset:** Primi 8 shard di FineWeb-Edu

**Output:** `data/nanochat_tok.model`

**Comando:**
```bash
python scripts/tok_train.py \
    --vocab_size=65536 \
    --out_path=data/nanochat_tok.model
```

### 5.3 Stage 2: Base Pretraining

#### Script: `scripts/base_train.py`

**Obiettivo:** Apprendere conoscenza generale da 11.2B token

**Hyperparameter:**
```python
# Model
depth = 20                   # Transformer layers
dim = 1024                   # Hidden dimension
n_heads = 16                 # Attention heads

# Training
total_batch_size = 524288    # 512K tokens per update
seq_len = 2048              # Context length
learning_rate = 0.001       # Peak LR
warmup_iters = 250          # Warmup steps
num_iterations = 21000      # Total updates

# Optimization
muon_lr = 0.001             # Muon optimizer (matrices)
adamw_lr = 0.001            # AdamW (embeddings)
weight_decay = 0.0          # No weight decay

# Data
train_data_path = "data/FineWeb-Edu"
train_shards = 216          # ~21.6B tokens
```

**Chinchilla Scaling:**
- Modello: 561M parametri
- Ratio: 20 token/parametro
- Target: 11.2B token

**Dual Optimizer Strategy:**

```python
# Muon per matrici (W, K, V, O, MLP)
optimizer_muon = Muon(
    matrices_params,
    lr=muon_lr,
    momentum=0.95,
    nesterov=True
)

# AdamW per embeddings
optimizer_adamw = torch.optim.AdamW(
    [tok_embeddings, lm_head],
    lr=adamw_lr,
    betas=(0.9, 0.95)
)
```

**Learning Rate Schedule:**
```python
def get_lr(iter):
    # Warmup
    if iter < warmup_iters:
        return learning_rate * (iter + 1) / warmup_iters

    # Cooldown (last 20%)
    if iter > num_iterations - cooldown_iters:
        decay = (num_iterations - iter) / cooldown_iters
        return min_lr + (learning_rate - min_lr) * decay

    # Cosine decay
    progress = (iter - warmup_iters) / (num_iterations - warmup_iters)
    return min_lr + (learning_rate - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
```

**Valutazione:**
- Ogni 2000 step: CORE metric (perplexity)
- Logging automatico su wandb
- Checkpoint ogni 10,000 step

**Output:** `models/base_d20.pt`

### 5.4 Stage 3: Midtraining

#### Script: `scripts/mid_train.py`

**Obiettivo:** Insegnare formato conversazionale e tool use

**Dataset Mixture:**
```python
mixture = [
    ('SmolTalk', 0.81, 460_000),      # Conversazioni
    ('MMLU_auxiliary', 0.18, 100_000), # Multiple choice
    ('GSM8K', 0.01, 8_000)             # Math + calculator
]
```

**Hyperparameter:**
```python
total_batch_size = 524288    # Stesso di base
seq_len = 2048
learning_rate = 0.0005       # 50% del base
num_iterations = 1100        # 1 epoca
```

**Novità:**
- Token speciali attivati: `<|user|>`, `<|assistant|>`, `<|end|>`
- Tool use: `<|python|>`, `<|output|>`
- Loss solo sulla risposta dell'assistente

**Esempio di Sequenza:**
```
<|user|>What is 123 * 456?<|end|>
<|assistant|>
<|python|>
result = 123 * 456
print(result)
<|end_python|>
<|output|>56088<|end_output|>
The answer is 56,088.
<|end|>
```

**Loss Masking:**
```python
# NO loss on user input
labels[tokens == USER_TOKEN] = -1
labels[tokens == END_TOKEN] = -1

# YES loss on assistant response
# (logits predetti vs target)
```

**Output:** `models/mid_d20.pt`

### 5.5 Stage 4: Supervised Finetuning (SFT)

#### Script: `scripts/chat_sft.py`

**Obiettivo:** Ottimizzazione finale su task specifici

**Dataset Mixture:**
```python
mixture = [
    ('ARC-Easy', 0.16, 2376),
    ('ARC-Challenge', 0.05, 1172),
    ('GSM8K', 0.4, 7473),
    ('SmolTalk', 0.39, 10000)  # Subset
]
```

**Hyperparameter:**
```python
total_batch_size = 65536     # 1/8 del base (più piccolo!)
learning_rate = 0.00002      # 2% del base (molto basso!)
num_iterations = 320         # ~3 epoche
device_batch_size = 4        # Piccolo batch, alta grad accum
```

**Strategia:**
- Batch piccoli per high-quality data
- LR basso per non "dimenticare" conoscenza base
- Multiple epoche (overfitting controllato)

**Output:** `models/chat_d20.pt`

### 5.6 Stage 5: Reinforcement Learning (Opzionale)

#### Script: `scripts/chat_rl.py`

**Obiettivo:** Migliorare accuratezza matematica via reward shaping

**Algoritmo:** REINFORCE con baseline

**Dataset:** Solo GSM8K (8K math problems)

**Reward Function:**
```python
def compute_reward(output, ground_truth):
    # Estrae risposta finale
    pred = extract_answer(output)

    if pred == ground_truth:
        return 1.0   # Risposta corretta
    else:
        return -1.0  # Risposta sbagliata
```

**Tool Use Forcing:**
```python
# Se output contiene <|python|>, esegui codice
if '<|python|>' in output:
    code = extract_python_block(output)
    result = safe_execute(code)

    # Force-inject output
    output = output.replace(
        '<|end_python|>',
        f'<|end_python|>\n<|output|>{result}<|end_output|>'
    )
```

**Policy Gradient:**
```python
# Sample da modello
output, log_probs = model.generate_with_log_probs(prompt)

# Compute reward
reward = compute_reward(output, ground_truth)

# REINFORCE loss
baseline = running_mean_reward
advantage = reward - baseline
loss = -(log_probs * advantage).mean()

# Update
loss.backward()
optimizer.step()
```

**Risultati Attesi:**
- Pre-RL: ~67% accuracy su GSM8K
- Post-RL: ~80% accuracy

**Output:** `models/chat_rl_d20.pt`

### 5.7 Sistema di Configurazione

nanochat usa il **"Poor Man's Configurator"**:

```python
# scripts/base_train.py (esempio)

# ========================================
# DEFAULT HYPERPARAMETERS
# ========================================
depth = 20
dim = 1024
n_heads = 16
total_batch_size = 524288
learning_rate = 0.001
# ... (altri parametri)

# ========================================
# OVERRIDE VIA COMMAND LINE
# ========================================
exec(open('nanochat/configurator.py').read())
```

**`nanochat/configurator.py`:**
```python
import sys

for arg in sys.argv[1:]:
    if arg.startswith('--'):
        key, value = arg[2:].split('=')

        # Try numeric
        try:
            value = int(value)
        except:
            try:
                value = float(value)
            except:
                pass  # Keep as string

        # Set global
        globals()[key] = value
```

**Uso:**
```bash
python scripts/base_train.py \
    --depth=26 \
    --learning_rate=0.0005 \
    --total_batch_size=262144
```

**Vantaggi:**
- Zero boilerplate
- Hyperparameter visibili nel codice
- Override selettivi

### 5.8 Checkpoint Management

#### Salvataggio

```python
from nanochat.checkpoint_manager import save_checkpoint

save_checkpoint(
    model=model,
    optimizer=optimizer,
    iteration=step,
    config=config,
    path=f"models/base_d{depth}.pt"
)
```

**Contenuto Checkpoint:**
```python
{
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'iteration': step,
    'config': {...},
    'git_hash': get_git_hash(),
    'timestamp': datetime.now(),
    'loss': current_loss,
}
```

#### Caricamento

```python
from nanochat.checkpoint_manager import load_checkpoint

checkpoint = load_checkpoint(path)
model.load_state_dict(checkpoint['model'])
optimizer.load_state_dict(checkpoint['optimizer'])
start_iter = checkpoint['iteration']
```

### 5.9 Distributed Training

nanochat supporta DDP (Distributed Data Parallel):

```bash
# Single GPU
python scripts/base_train.py

# Multi-GPU (8xGPU)
torchrun --nproc_per_node=8 scripts/base_train.py
```

**Codice:**
```python
import torch.distributed as dist

# Init process group
if 'RANK' in os.environ:
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    ddp = True
else:
    ddp = False

# Wrap model
if ddp:
    model = DDP(model, device_ids=[local_rank])

# Gradient accumulation auto-scaling
world_size = dist.get_world_size() if ddp else 1
grad_accum_steps = total_batch_size // (device_batch_size * seq_len * world_size)
```

**Automatic Fallback:**
- 8 GPU: Nessun grad accumulation
- 1 GPU: Grad accum × 8 (stesso batch effettivo)
- Identici risultati, solo più lento

---

## Capitolo 6: Dataloader e Gestione Dati

### 6.1 FineWeb-Edu Dataset

**Fonte:** HuggingFace `HuggingFaceFW/fineweb-edu`

**Caratteristiche:**
- **Size:** ~100B token (~300GB raw text)
- **Formato:** 1822 shard parquet
- **Contenuto:** Testo educativo di alta qualità dal web
- **Preprocessing:** Già tokenizzato e filtrato

**Struttura Shard:**
```
data/FineWeb-Edu/
├── shard_00000.parquet  (~100GB tokens)
├── shard_00001.parquet
├── ...
└── shard_01821.parquet
```

### 6.2 Download Automatico

#### Script: `nanochat/dataset.py`

```python
def download_fineweb_edu(num_shards=248, data_root="data"):
    """Download FineWeb-Edu dataset"""
    from datasets import load_dataset

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True
    )

    os.makedirs(f"{data_root}/FineWeb-Edu", exist_ok=True)

    for i in range(num_shards):
        output_file = f"{data_root}/FineWeb-Edu/shard_{i:05d}.parquet"

        if os.path.exists(output_file):
            print(f"Shard {i} già esistente, skip")
            continue

        # Download e salva
        shard_data = dataset.take(SHARD_SIZE)
        save_parquet(shard_data, output_file)
```

**In speedrun.sh:**
```bash
# Download primi 8 shard (per tokenizer)
python -c "from nanochat.dataset import download; download(8)"

# Download resto in background (parallelo al tokenizer training)
python -c "from nanochat.dataset import download; download(240)" &
```

### 6.3 DataLoader Architecture

#### File: `nanochat/dataloader.py`

**Design Goals:**
1. Streaming da disk (non carica tutto in RAM)
2. Buffer circolare per smooth fetching
3. Supporto multi-worker
4. Deterministic shuffling

#### Implementazione

```python
from collections import deque
import parquet

class DataLoader:
    def __init__(
        self,
        data_root,
        batch_size,
        seq_len,
        num_workers=4,
        buffer_size=1000
    ):
        self.data_root = data_root
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.buffer = deque(maxlen=buffer_size)

        # Find all shards
        self.shards = sorted(glob(f"{data_root}/*.parquet"))
        self.current_shard = 0

    def __iter__(self):
        return self

    def __next__(self):
        # Refill buffer if needed
        while len(self.buffer) < self.batch_size * self.seq_len:
            self._load_next_shard()

        # Sample batch
        batch = []
        for _ in range(self.batch_size):
            seq = [self.buffer.popleft() for _ in range(self.seq_len + 1)]
            batch.append(seq)

        # Convert to tensor
        batch = torch.tensor(batch, dtype=torch.long)

        # Input: batch[:, :-1], Target: batch[:, 1:]
        return batch[:, :-1], batch[:, 1:]
```

#### Shard Loading

```python
def _load_next_shard(self):
    """Load next parquet shard into buffer"""
    if self.current_shard >= len(self.shards):
        raise StopIteration

    shard_path = self.shards[self.current_shard]
    print(f"Loading {shard_path}...")

    # Read parquet
    table = parquet.read_table(shard_path)
    tokens = table['tokens'].to_pylist()

    # Add to buffer
    self.buffer.extend(tokens)

    self.current_shard += 1
```

### 6.4 Streaming Iterator

Per supportare dataset infiniti:

```python
def parquets_iter_batched(
    data_root,
    batch_size,
    seq_len,
    rank=0,
    world_size=1
):
    """Infinite iterator over parquet shards"""

    shards = sorted(glob(f"{data_root}/*.parquet"))

    # Shard splitting per DDP
    shards = shards[rank::world_size]

    while True:  # Infinite loop!
        for shard in shards:
            table = parquet.read_table(shard)
            tokens = table['tokens'].to_numpy()

            # Yield batches
            for i in range(0, len(tokens) - seq_len, batch_size * seq_len):
                batch = tokens[i:i + batch_size * seq_len]
                batch = batch.reshape(batch_size, seq_len)

                yield torch.from_numpy(batch)
```

**Uso nel Training:**
```python
train_loader = parquets_iter_batched(
    data_root="data/FineWeb-Edu",
    batch_size=32,
    seq_len=2048,
    rank=dist.get_rank(),
    world_size=dist.get_world_size()
)

for step in range(num_iterations):
    batch = next(train_loader)
    # ... training ...
```

### 6.5 Task Datasets

#### File: `nanochat/tasks/`

Ogni task è un modulo Python con interfaccia standard:

```python
class Task:
    @staticmethod
    def get_task_dataset():
        """Returns list of examples"""
        pass

    @staticmethod
    def render_example(example, tokenizer):
        """Convert example to conversation format"""
        pass

    @staticmethod
    def score(model_output, ground_truth):
        """Compute accuracy/score"""
        pass
```

#### Esempio: MMLU

```python
# nanochat/tasks/mmlu.py

def get_task_dataset():
    """Load MMLU dataset"""
    from datasets import load_dataset

    dataset = load_dataset("cais/mmlu", "all")
    return dataset['test']

def render_example(example, tokenizer):
    """
    Format: Multiple choice question

    Question: What is the capital of France?
    A) London
    B) Paris
    C) Berlin
    D) Madrid

    Answer: B
    """
    choices = example['choices']
    question = example['question']

    prompt = f"Question: {question}\n"
    for i, choice in enumerate(choices):
        prompt += f"{chr(65+i)}) {choice}\n"
    prompt += "\nAnswer:"

    conversation = [
        {"role": "user", "content": prompt}
    ]

    return tokenizer.render_conversation(conversation)

def score(model_output, ground_truth):
    """Extract answer and compare"""
    # Extract first letter from model output
    pred = model_output.strip()[0].upper()

    return 1.0 if pred == ground_truth else 0.0
```

#### Task Mixture

Per combinare più task:

```python
class MixtureTask:
    def __init__(self, tasks, weights):
        """
        tasks: List of Task objects
        weights: List of sampling probabilities
        """
        self.tasks = tasks
        self.weights = np.array(weights) / sum(weights)

    def sample_example(self):
        """Sample from mixture"""
        task_idx = np.random.choice(len(self.tasks), p=self.weights)
        task = self.tasks[task_idx]

        dataset = task.get_task_dataset()
        example = random.choice(dataset)

        return task, example
```

**Uso:**
```python
mixture = MixtureTask(
    tasks=[MMLU(), ARC(), GSM8K()],
    weights=[0.5, 0.3, 0.2]
)

for _ in range(1000):
    task, example = mixture.sample_example()
    tokens = task.render_example(example, tokenizer)
    # ... train on tokens ...
```

### 6.6 Caching e Ottimizzazioni

#### Tokenized Cache

Per evitare re-tokenizzazione:

```python
def get_cached_dataset(task_name, tokenizer, cache_dir="cache"):
    cache_path = f"{cache_dir}/{task_name}_tokenized.pkl"

    if os.path.exists(cache_path):
        print(f"Loading cached {task_name}")
        return pickle.load(open(cache_path, 'rb'))

    # Generate and cache
    task = get_task(task_name)
    dataset = task.get_task_dataset()

    tokenized = []
    for example in tqdm(dataset):
        tokens = task.render_example(example, tokenizer)
        tokenized.append(tokens)

    os.makedirs(cache_dir, exist_ok=True)
    pickle.dump(tokenized, open(cache_path, 'wb'))

    return tokenized
```

#### Memory Mapping

Per dataset molto grandi:

```python
import numpy as np

def create_memmap(parquet_files, output_path):
    """Convert parquet to memory-mapped numpy array"""

    # Count total tokens
    total = sum(len(parquet.read_table(f)['tokens']) for f in parquet_files)

    # Create memmap
    mmap = np.memmap(
        output_path,
        dtype='uint16',
        mode='w+',
        shape=(total,)
    )

    # Fill
    offset = 0
    for f in parquet_files:
        tokens = parquet.read_table(f)['tokens'].to_numpy()
        mmap[offset:offset+len(tokens)] = tokens
        offset += len(tokens)

    return mmap

# Uso
tokens = np.memmap('data/fineweb.mmap', dtype='uint16', mode='r')
batch = tokens[1000:1000+2048]  # Instant access!
```

---

## Capitolo 7: Sistema di Inferenza

### 7.1 Engine di Inferenza

#### File: `nanochat/engine.py`

Il motore di inferenza implementa generazione efficiente con KV caching.

#### Componenti Principali

```python
class Engine:
    def __init__(self, model, tokenizer, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

        # KV cache
        self.cache = None

    def generate(
        self,
        prompt,
        max_tokens=100,
        temperature=1.0,
        top_p=0.9,
        stream=False
    ):
        """Generate completion"""
        # ... implementation ...
```

### 7.2 KV Cache

#### Problema Senza Cache

Generazione standard (inefficiente):

```python
# Token 0: Compute K,V for position 0
# Token 1: Re-compute K,V for positions 0,1
# Token 2: Re-compute K,V for positions 0,1,2
# ...
# O(N²) computation!
```

#### Soluzione: KV Cache

```python
class KVCache:
    def __init__(self, batch_size, max_seq_len, n_layers, n_heads, head_dim):
        self.k_cache = torch.zeros(
            n_layers, batch_size, max_seq_len, n_heads, head_dim
        )
        self.v_cache = torch.zeros(
            n_layers, batch_size, max_seq_len, n_heads, head_dim
        )
        self.current_len = 0

    def update(self, layer_idx, k, v):
        """Add new K,V to cache"""
        pos = self.current_len
        self.k_cache[layer_idx, :, pos] = k
        self.v_cache[layer_idx, :, pos] = v

    def get(self, layer_idx):
        """Get cached K,V up to current position"""
        return (
            self.k_cache[layer_idx, :, :self.current_len],
            self.v_cache[layer_idx, :, :self.current_len]
        )
```

#### Modified Attention

```python
class Attention(nn.Module):
    def forward(self, x, freqs_cis, cache=None):
        B, T, _ = x.shape

        # Compute Q, K, V for new token
        q = self.wq(x)  # (B, T, dim)
        k = self.wk(x)  # (B, T, head_dim)  [MQA!]
        v = self.wv(x)  # (B, T, head_dim)

        # Apply RoPE
        q, k = apply_rope(q, k, freqs_cis)

        # Use cache if available
        if cache is not None:
            k_cached, v_cached = cache.get(self.layer_idx)
            k = torch.cat([k_cached, k], dim=1)
            v = torch.cat([v_cached, v], dim=1)
            cache.update(self.layer_idx, k[:, -1:], v[:, -1:])

        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        return self.wo(out)
```

**Speedup:**
- Senza cache: O(N²) per N token
- Con cache: O(N) per N token
- **~100x faster** per sequenze lunghe!

### 7.3 Sampling Strategies

#### Temperature Sampling

```python
def sample_with_temperature(logits, temperature=1.0):
    """
    Temperature controls randomness:
    - temperature = 0.0: argmax (greedy)
    - temperature = 1.0: sample from distribution
    - temperature > 1.0: more random
    - temperature < 1.0: more confident
    """
    if temperature == 0:
        return torch.argmax(logits, dim=-1)

    # Scale logits
    logits = logits / temperature

    # Sample
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
```

#### Top-P (Nucleus) Sampling

```python
def sample_top_p(logits, top_p=0.9):
    """
    Sample from smallest set of tokens with cumulative prob >= top_p

    Example:
    probs = [0.5, 0.3, 0.15, 0.05]
    top_p = 0.8
    -> sample from [0.5, 0.3] (sum = 0.8)
    """
    # Sort probabilities
    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)

    # Compute cumulative
    cumsum = torch.cumsum(sorted_probs, dim=-1)

    # Find cutoff
    cutoff_idx = torch.searchsorted(cumsum, top_p)

    # Zero out low-prob tokens
    sorted_probs[cutoff_idx+1:] = 0

    # Renormalize and sample
    sorted_probs = sorted_probs / sorted_probs.sum()
    sampled_idx = torch.multinomial(sorted_probs, num_samples=1)

    return sorted_indices[sampled_idx]
```

#### Combined Sampling

```python
def sample(logits, temperature=1.0, top_p=0.9):
    """Apply temperature then top-p"""
    # Temperature
    if temperature != 1.0:
        logits = logits / temperature

    # Top-p
    if top_p < 1.0:
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)

        # Mask
        mask = cumsum <= top_p
        mask[0] = True  # Keep at least one token

        logits = torch.where(
            mask[sorted_indices.argsort()],
            logits,
            torch.tensor(float('-inf'))
        )

    # Sample
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
```

### 7.4 Generazione Completa

```python
@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt,
    max_tokens=100,
    temperature=1.0,
    top_p=0.9,
    stop_tokens=None
):
    """Full generation with all features"""

    # Encode prompt
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor([tokens], dtype=torch.long, device=model.device)

    # Initialize cache
    cache = KVCache(
        batch_size=1,
        max_seq_len=2048,
        n_layers=model.config.depth,
        n_heads=model.config.n_heads,
        head_dim=model.config.dim // model.config.n_heads
    )

    # Generate
    generated = []
    for _ in range(max_tokens):
        # Forward pass (only last token if using cache)
        if cache.current_len > 0:
            input_tokens = tokens[:, -1:]
        else:
            input_tokens = tokens

        logits = model(input_tokens, cache=cache)

        # Sample next token
        next_token = sample(
            logits[:, -1, :],
            temperature=temperature,
            top_p=top_p
        )

        # Check stop condition
        if stop_tokens and next_token.item() in stop_tokens:
            break

        # Append
        tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)
        generated.append(next_token.item())

        # Update cache position
        cache.current_len += 1

    # Decode
    return tokenizer.decode(generated)
```

### 7.5 Streaming Generation

Per output real-time (come ChatGPT):

```python
def generate_stream(model, tokenizer, prompt, **kwargs):
    """Generator that yields tokens as they're generated"""

    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor([tokens], dtype=torch.long)

    cache = KVCache(...)

    for _ in range(kwargs.get('max_tokens', 100)):
        # Generate next token
        logits = model(tokens[:, -1:] if cache.current_len > 0 else tokens, cache=cache)
        next_token = sample(logits[:, -1, :], **kwargs)

        # Yield decoded token
        yield tokenizer.decode([next_token.item()])

        # Update
        tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)
        cache.current_len += 1
```

**Uso:**
```python
for chunk in generate_stream(model, tokenizer, "Hello"):
    print(chunk, end='', flush=True)
# Output: H e l l o ,   w o r l d !
```

### 7.6 Batch Generation

Per generare multiple completions in parallelo:

```python
def generate_batch(model, tokenizer, prompts, max_tokens=100):
    """Generate for multiple prompts simultaneously"""

    batch_size = len(prompts)

    # Encode and pad
    token_lists = [tokenizer.encode(p) for p in prompts]
    max_len = max(len(t) for t in token_lists)

    tokens = torch.zeros(batch_size, max_len, dtype=torch.long)
    for i, t in enumerate(token_lists):
        tokens[i, :len(t)] = torch.tensor(t)

    # Attention mask for padding
    mask = (tokens != 0).float()

    # Cache per batch
    cache = KVCache(batch_size=batch_size, ...)

    # Generate
    for _ in range(max_tokens):
        logits = model(tokens, mask=mask, cache=cache)
        next_tokens = sample(logits[:, -1, :])

        tokens = torch.cat([tokens, next_tokens.unsqueeze(1)], dim=1)
        mask = torch.cat([mask, torch.ones(batch_size, 1)], dim=1)

        cache.current_len += 1

    # Decode
    return [tokenizer.decode(t.tolist()) for t in tokens]
```

### 7.7 Tool Use: Calculator

nanochat supporta tool use tramite token speciali:

```python
def generate_with_tools(model, tokenizer, prompt):
    """Generate with calculator tool support"""

    conversation = [{"role": "user", "content": prompt}]
    max_turns = 5

    for turn in range(max_turns):
        # Generate response
        tokens = tokenizer.render_conversation(conversation)
        output = generate(model, tokenizer, tokens, max_tokens=200)

        # Check for tool use
        if '<|python|>' in output:
            # Extract code
            code_start = output.index('<|python|>') + len('<|python|>')
            code_end = output.index('<|end_python|>')
            code = output[code_start:code_end]

            # Execute (safely!)
            result = execute_python(code)

            # Inject result
            output = output.replace(
                '<|end_python|>',
                f'<|end_python|>\n<|output|>{result}<|end_output|>'
            )

            # Continue generation
            conversation.append({"role": "assistant", "content": output})
            continue

        # No tool use, done
        break

    return output

def execute_python(code):
    """Safe execution for calculator"""
    # Only allow math operations
    allowed = {
        'abs', 'min', 'max', 'sum', 'round',
        'pow', 'sqrt', 'sin', 'cos', 'tan'
    }

    # Parse and check
    import ast
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if node.func.id not in allowed:
                return "Error: Unsafe function"

    # Execute
    try:
        result = eval(code, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"
```

**Esempio Interazione:**

```
User: What is 123 * 456 + 789?
Assistant:
<|python|>
result = 123 * 456 + 789
print(result)
<|end_python|>
<|output|>56877<|end_output|>
The answer is 56,877.
<|end|>
```

**Risultato:**
- Model genera Python code
- Sistema esegue in sandbox
- Output viene iniettato nella conversazione
- Model usa l'output per risposta finale

---

## Capitolo 8: Valutazione e Metriche

### 8.1 Metriche di Valutazione

nanochat valuta i modelli su diversi benchmark:

#### A. CORE Metric

**Perplessità media su diverse fonti:**

```python
def evaluate_core(model, tokenizer):
    """
    CORE = Combination Of Reasoning Evaluations

    Fonti:
    - Wikipedia
    - Books
    - Code
    - Scientific papers
    """
    datasets = ['wikipedia', 'books3', 'github', 'arxiv']

    total_loss = 0
    total_tokens = 0

    for dataset in datasets:
        data = load_dataset(dataset, split='test')

        for batch in data:
            tokens = tokenizer.encode(batch['text'])
            logits, loss = model(tokens, targets=tokens)

            total_loss += loss.item() * len(tokens)
            total_tokens += len(tokens)

    # Perplexity = exp(average loss)
    core_metric = math.exp(total_loss / total_tokens)
    return core_metric
```

**Interpretazione:**
- < 10: Eccellente
- 10-20: Buono
- 20-40: Mediocre
- \> 40: Poor

#### B. Task-Specific Metrics

**1. MMLU (Massive Multitask Language Understanding)**

```python
def evaluate_mmlu(model, tokenizer):
    """57 subject multiple choice"""
    from nanochat.tasks.mmlu import get_task_dataset, render_example

    dataset = get_task_dataset()
    correct = 0
    total = 0

    for example in dataset:
        # Render as conversation
        tokens = render_example(example, tokenizer)

        # Generate answer
        output = generate(model, tokenizer, tokens, max_tokens=1)
        pred = output.strip()[0].upper()  # A, B, C, or D

        # Compare
        if pred == example['answer']:
            correct += 1
        total += 1

    return correct / total
```

**Target:** ~55-60% per modelli 500M

**2. ARC (AI2 Reasoning Challenge)**

```python
def evaluate_arc(model, tokenizer, difficulty='Challenge'):
    """Science questions (Easy/Challenge)"""
    from datasets import load_dataset

    dataset = load_dataset('ai2_arc', f'ARC-{difficulty}')
    # ... similar to MMLU ...
```

**Target:**
- ARC-Easy: ~75%
- ARC-Challenge: ~45%

**3. GSM8K (Math Reasoning)**

```python
def evaluate_gsm8k(model, tokenizer, use_calculator=True):
    """Grade school math problems"""
    dataset = load_dataset('gsm8k', 'main', split='test')

    correct = 0
    for problem in dataset:
        # Generate with calculator
        output = generate_with_tools(
            model,
            tokenizer,
            problem['question']
        )

        # Extract final answer
        pred_answer = extract_number(output)
        true_answer = problem['answer'].split('####')[-1].strip()

        if pred_answer == true_answer:
            correct += 1

    return correct / len(dataset)
```

**Target:**
- Senza calculator: ~35-40%
- Con calculator: ~67%
- Post-RL: ~80%

**4. HumanEval (Code Generation)**

```python
def evaluate_humaneval(model, tokenizer):
    """Python function completion"""
    from datasets import load_dataset

    dataset = load_dataset('openai_humaneval')

    pass_at_1 = 0
    for problem in dataset:
        # Generate code
        prompt = problem['prompt']
        code = generate(model, tokenizer, prompt, max_tokens=512)

        # Test with unit tests
        if run_tests(code, problem['tests']):
            pass_at_1 += 1

    return pass_at_1 / len(dataset)
```

**Target:** ~15-25% pass@1 per modelli 500M

### 8.2 Script di Valutazione

#### Base Evaluation: `scripts/base_eval.py`

```python
#!/usr/bin/env python3
"""
Evaluate base model on CORE metric
"""

import torch
from nanochat import GPT, Tokenizer
from nanochat.checkpoint_manager import load_checkpoint

# ===== CONFIGURATION =====
checkpoint_path = "models/base_d20.pt"
device = "cuda"

# Load model
checkpoint = load_checkpoint(checkpoint_path)
model = GPT(checkpoint['config'])
model.load_state_dict(checkpoint['model'])
model = model.to(device)
model.eval()

# Load tokenizer
tokenizer = Tokenizer()

# Evaluate
print("Evaluating CORE metric...")
core = evaluate_core(model, tokenizer)
print(f"CORE perplexity: {core:.2f}")

# Log to wandb
import wandb
wandb.log({"core_perplexity": core})
```

**Uso:**
```bash
python scripts/base_eval.py --checkpoint_path=models/base_d20.pt
```

#### Chat Evaluation: `scripts/chat_eval.py`

```python
#!/usr/bin/env python3
"""
Comprehensive chat model evaluation
"""

# ===== CONFIGURATION =====
checkpoint_path = "models/chat_d20.pt"
tasks = ['mmlu', 'arc_easy', 'arc_challenge', 'gsm8k', 'humaneval']

# ... load model ...

# Evaluate all tasks
results = {}
for task_name in tasks:
    print(f"\nEvaluating {task_name}...")

    if task_name == 'mmlu':
        score = evaluate_mmlu(model, tokenizer)
    elif task_name == 'arc_easy':
        score = evaluate_arc(model, tokenizer, 'Easy')
    elif task_name == 'arc_challenge':
        score = evaluate_arc(model, tokenizer, 'Challenge')
    elif task_name == 'gsm8k':
        score = evaluate_gsm8k(model, tokenizer, use_calculator=True)
    elif task_name == 'humaneval':
        score = evaluate_humaneval(model, tokenizer)

    results[task_name] = score
    print(f"{task_name}: {score:.1%}")

# Print summary
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
for task, score in results.items():
    print(f"{task:20s}: {score:.1%}")

# Average
avg = sum(results.values()) / len(results)
print(f"{'Average':20s}: {avg:.1%}")
```

**Uso:**
```bash
python scripts/chat_eval.py --checkpoint_path=models/chat_d20.pt
```

### 8.3 Distributed Evaluation

Per valutare velocemente su multi-GPU:

```python
import torch.distributed as dist

def evaluate_distributed(model, dataset, rank, world_size):
    """Split dataset across GPUs"""

    # Each GPU gets a shard
    shard = dataset[rank::world_size]

    local_correct = 0
    local_total = len(shard)

    for example in shard:
        # ... evaluate ...
        if is_correct:
            local_correct += 1

    # All-reduce to get global stats
    correct_tensor = torch.tensor(local_correct, device='cuda')
    total_tensor = torch.tensor(local_total, device='cuda')

    dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)

    # Only rank 0 prints
    if rank == 0:
        accuracy = correct_tensor.item() / total_tensor.item()
        print(f"Accuracy: {accuracy:.1%}")

    return accuracy
```

**Speedup:** 8x faster su 8 GPU

### 8.4 Report Generation

Al termine della pipeline, `speedrun.sh` genera un report markdown:

```python
def generate_report(metrics, output_path='report.md'):
    """Generate comprehensive training report"""

    report = f"""# nanochat Training Report

## System Information

- **Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Git Hash**: {get_git_hash()}
- **Python**: {sys.version.split()[0]}
- **PyTorch**: {torch.__version__}
- **CUDA**: {torch.version.cuda}

## Model Configuration

```python
depth = {config.depth}
dim = {config.dim}
n_heads = {config.n_heads}
vocab_size = {config.vocab_size}
```

**Total Parameters**: {count_parameters(model):,}

## Training Metrics

### Base Pretraining

| Metric | Value |
|--------|-------|
| Total Tokens | {metrics['base']['total_tokens']:,} |
| Training Steps | {metrics['base']['steps']:,} |
| Final Loss | {metrics['base']['final_loss']:.4f} |
| CORE Perplexity | {metrics['base']['core']:.2f} |
| Time | {metrics['base']['time_hours']:.1f} hours |

### Midtraining

| Metric | Value |
|--------|-------|
| Examples | {metrics['mid']['examples']:,} |
| Steps | {metrics['mid']['steps']:,} |
| Final Loss | {metrics['mid']['final_loss']:.4f} |
| Time | {metrics['mid']['time_hours']:.1f} hours |

### Supervised Finetuning

| Metric | Value |
|--------|-------|
| Examples | {metrics['sft']['examples']:,} |
| Steps | {metrics['sft']['steps']:,} |
| Final Loss | {metrics['sft']['final_loss']:.4f} |
| Time | {metrics['sft']['time_hours']:.1f} hours |

## Evaluation Results

| Task | Accuracy |
|------|----------|
| MMLU | {metrics['eval']['mmlu']:.1%} |
| ARC-Easy | {metrics['eval']['arc_easy']:.1%} |
| ARC-Challenge | {metrics['eval']['arc_challenge']:.1%} |
| GSM8K | {metrics['eval']['gsm8k']:.1%} |
| HumanEval | {metrics['eval']['humaneval']:.1%} |
| **Average** | **{metrics['eval']['average']:.1%}** |

## Cost Estimate

- **GPU Type**: 8x H100 (80GB)
- **Total Time**: {total_time:.1f} hours
- **Cloud Cost**: ~${total_time * 30:.2f} (@ $30/hr for 8xH100)

## Notes

{metrics.get('notes', 'No additional notes.')}
"""

    with open(output_path, 'w') as f:
        f.write(report)

    print(f"Report saved to {output_path}")
```

**Output:** `report.md` con tutti i dettagli del training

---

## Capitolo 9: Interfacce Utente

### 9.1 CLI Chat Interface

#### Script: `scripts/chat_cli.py`

Interfaccia da terminale per chattare con il modello:

```python
#!/usr/bin/env python3
"""
Interactive CLI chat with nanochat
"""

import torch
from nanochat import GPT, Tokenizer
from nanochat.engine import generate_stream

# ===== CONFIGURATION =====
checkpoint_path = "models/chat_d20.pt"
temperature = 0.8
top_p = 0.9
max_tokens = 500

# Load model
print("Loading model...")
checkpoint = torch.load(checkpoint_path)
model = GPT(checkpoint['config'])
model.load_state_dict(checkpoint['model'])
model = model.to('cuda')
model.eval()

tokenizer = Tokenizer()

# Conversation history
conversation = []

print("nanochat CLI")
print("=" * 50)
print("Type 'exit' to quit, 'clear' to reset conversation")
print("=" * 50)

while True:
    # Get user input
    user_input = input("\nYou: ").strip()

    if user_input.lower() == 'exit':
        break
    elif user_input.lower() == 'clear':
        conversation = []
        print("Conversation cleared.")
        continue
    elif not user_input:
        continue

    # Add to history
    conversation.append({"role": "user", "content": user_input})

    # Render conversation
    tokens = tokenizer.render_conversation(conversation)

    # Generate response (streaming)
    print("\nAssistant: ", end='', flush=True)

    response = ""
    for chunk in generate_stream(
        model,
        tokenizer,
        tokens,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    ):
        print(chunk, end='', flush=True)
        response += chunk

    print()  # Newline

    # Add response to history
    conversation.append({"role": "assistant", "content": response})
```

**Uso:**
```bash
python scripts/chat_cli.py \
    --checkpoint_path=models/chat_d20.pt \
    --temperature=0.8 \
    --top_p=0.9
```

**Features:**
- Streaming output (real-time)
- Conversation history
- Comandi: `exit`, `clear`
- Configurazione temperatura/top_p

### 9.2 Web UI (FastAPI)

#### Script: `scripts/chat_web.py`

Server web con interfaccia grafica:

```python
#!/usr/bin/env python3
"""
Web UI for nanochat using FastAPI
"""

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import torch
import asyncio
from nanochat import GPT, Tokenizer
from nanochat.engine import generate_stream

app = FastAPI()

# Load model (global)
print("Loading model...")
checkpoint = torch.load("models/chat_d20.pt")
model = GPT(checkpoint['config']).to('cuda').eval()
model.load_state_dict(checkpoint['model'])
tokenizer = Tokenizer()

# Serve static files
app.mount("/static", StaticFiles(directory="webui"), name="static")

@app.get("/")
async def get_index():
    """Serve main page"""
    with open("webui/index.html") as f:
        return HTMLResponse(content=f.read())

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for streaming chat"""
    await websocket.accept()

    conversation = []

    while True:
        # Receive message
        data = await websocket.receive_json()
        user_message = data['message']

        # Add to conversation
        conversation.append({"role": "user", "content": user_message})

        # Render
        tokens = tokenizer.render_conversation(conversation)

        # Generate (streaming)
        response = ""
        for chunk in generate_stream(
            model,
            tokenizer,
            tokens,
            max_tokens=data.get('max_tokens', 500),
            temperature=data.get('temperature', 0.8),
            top_p=data.get('top_p', 0.9)
        ):
            # Send chunk to client
            await websocket.send_json({
                'type': 'chunk',
                'content': chunk
            })
            response += chunk

            # Small delay for smooth streaming
            await asyncio.sleep(0.01)

        # End of message
        await websocket.send_json({'type': 'done'})

        # Add to history
        conversation.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

#### Frontend: `webui/index.html`

```html
<!DOCTYPE html>
<html>
<head>
    <title>nanochat</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }
        #chat-container {
            background: white;
            border-radius: 10px;
            padding: 20px;
            height: 600px;
            overflow-y: auto;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .message {
            margin: 10px 0;
            padding: 10px 15px;
            border-radius: 8px;
        }
        .user {
            background: #007bff;
            color: white;
            margin-left: 20%;
        }
        .assistant {
            background: #e9ecef;
            margin-right: 20%;
        }
        #input-container {
            display: flex;
            gap: 10px;
        }
        #message-input {
            flex: 1;
            padding: 10px;
            border: 2px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
        }
        #send-button {
            padding: 10px 30px;
            background: #007bff;
            color: white;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
        }
        #send-button:hover {
            background: #0056b3;
        }
    </style>
</head>
<body>
    <h1>nanochat</h1>

    <div id="chat-container"></div>

    <div id="input-container">
        <input type="text" id="message-input" placeholder="Type your message...">
        <button id="send-button">Send</button>
    </div>

    <script>
        const chatContainer = document.getElementById('chat-container');
        const messageInput = document.getElementById('message-input');
        const sendButton = document.getElementById('send-button');

        // WebSocket connection
        const ws = new WebSocket('ws://localhost:8000/ws');

        let currentMessage = null;

        ws.onmessage = function(event) {
            const data = JSON.parse(event.data);

            if (data.type === 'chunk') {
                // Append chunk to current message
                if (!currentMessage) {
                    currentMessage = document.createElement('div');
                    currentMessage.className = 'message assistant';
                    chatContainer.appendChild(currentMessage);
                }
                currentMessage.textContent += data.content;
                chatContainer.scrollTop = chatContainer.scrollHeight;
            } else if (data.type === 'done') {
                // Message complete
                currentMessage = null;
            }
        };

        function sendMessage() {
            const text = messageInput.value.trim();
            if (!text) return;

            // Add user message to chat
            const userMsg = document.createElement('div');
            userMsg.className = 'message user';
            userMsg.textContent = text;
            chatContainer.appendChild(userMsg);

            // Send to server
            ws.send(JSON.stringify({
                message: text,
                temperature: 0.8,
                top_p: 0.9,
                max_tokens: 500
            }));

            // Clear input
            messageInput.value = '';
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }

        sendButton.onclick = sendMessage;
        messageInput.onkeypress = function(e) {
            if (e.key === 'Enter') sendMessage();
        };
    </script>
</body>
</html>
```

**Uso:**
```bash
python scripts/chat_web.py

# Apri browser su: http://localhost:8000
```

**Features:**
- WebSocket streaming
- UI moderna e responsive
- Real-time typing effect
- Configurazione parametri generazione

### 9.3 API REST (Opzionale)

Per integrazioni programmatiche:

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    temperature: float = 0.8
    top_p: float = 0.9
    max_tokens: int = 500

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Simple chat endpoint"""

    # Generate
    tokens = tokenizer.encode(request.message)
    output = generate(
        model,
        tokenizer,
        tokens,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p
    )

    return {"response": output}

@app.post("/api/complete")
async def complete(request: ChatRequest):
    """Text completion endpoint"""

    # Same as chat but no conversation formatting
    output = generate_raw(
        model,
        tokenizer,
        request.message,
        **request.dict(exclude={'message'})
    )

    return {"completion": output}
```

**Uso:**
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello!", "temperature": 0.8}'

# Response:
# {"response": "Hello! How can I help you today?"}
```

---

## Capitolo 10: Deployment e Ottimizzazioni

### 10.1 Model Compilation (torch.compile)

Per massimizzare performance su GPU moderne:

```python
import torch

# Load model
model = GPT(config).to('cuda')
model.load_state_dict(checkpoint['model'])

# Compile with torch.compile
model = torch.compile(
    model,
    mode='max-autotune',  # Massima ottimizzazione
    fullgraph=True        # Ottimizza tutto il grafo
)

# Warmup (importante!)
dummy_input = torch.randint(0, 65536, (1, 128), device='cuda')
for _ in range(10):
    _ = model(dummy_input)

# Ora è veloce!
output = model(real_input)  # ~2x faster
```

**Speedup:**
- Training: ~1.5-2x
- Inferenza: ~2-3x

### 10.2 Quantizzazione (INT8/FP8)

Per ridurre memoria e accelerare inferenza:

```python
import torch.quantization

# Post-Training Quantization
model_fp32 = GPT(config).to('cpu')
model_fp32.load_state_dict(checkpoint['model'])
model_fp32.eval()

# Quantize to INT8
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32,
    {torch.nn.Linear},  # Quantize linear layers
    dtype=torch.qint8
)

# Save
torch.save(model_int8.state_dict(), 'model_int8.pt')

# Inference (4x smaller, ~2x faster)
output = model_int8(input_tokens)
```

**Vantaggi:**
- Memoria: ~4x reduction
- Latenza: ~2x faster
- Accuracy loss: <1% su task

### 10.3 Model Export (ONNX)

Per deployment cross-platform:

```python
import torch.onnx

# Load model
model = GPT(config).to('cpu')
model.load_state_dict(checkpoint['model'])
model.eval()

# Dummy input
dummy_input = torch.randint(0, 65536, (1, 128))

# Export
torch.onnx.export(
    model,
    dummy_input,
    "nanochat.onnx",
    input_names=['input_ids'],
    output_names=['logits'],
    dynamic_axes={
        'input_ids': {0: 'batch', 1: 'sequence'},
        'logits': {0: 'batch', 1: 'sequence'}
    },
    opset_version=14
)

# Uso con ONNX Runtime
import onnxruntime as ort

session = ort.InferenceSession("nanochat.onnx")
output = session.run(
    ['logits'],
    {'input_ids': input_tokens.numpy()}
)
```

**Vantaggi:**
- Deploy su CPU efficiente
- Integrazione con TensorRT
- Mobile deployment (iOS/Android)

### 10.4 Distributed Serving

Per servire molti utenti:

#### Setup con vLLM

```python
from vllm import LLM, SamplingParams

# Carica con vLLM (ottimizzato per throughput)
llm = LLM(
    model="path/to/nanochat",
    tensor_parallel_size=4,  # 4 GPU
    max_num_seqs=256,        # Batch grande
    swap_space=4             # GB di swap
)

# Genera in batch
prompts = ["Hello", "What is AI?", "Write a poem"]
outputs = llm.generate(
    prompts,
    SamplingParams(temperature=0.8, top_p=0.9)
)

for output in outputs:
    print(output.outputs[0].text)
```

**Throughput:** ~100x batch vs singolo

#### Setup con Ray Serve

```python
from ray import serve
import torch

@serve.deployment(
    num_replicas=4,
    ray_actor_options={"num_gpus": 1}
)
class NanoChatModel:
    def __init__(self):
        self.model = GPT(config).to('cuda')
        self.model.load_state_dict(torch.load("model.pt"))
        self.tokenizer = Tokenizer()

    async def __call__(self, request):
        prompt = request.query_params['prompt']
        output = generate(self.model, self.tokenizer, prompt)
        return {"response": output}

# Deploy
serve.run(NanoChatModel.bind())
```

**Auto-scaling:** Replica in base al carico

### 10.5 Ottimizzazioni Memoria

#### Gradient Checkpointing

Per training di modelli grandi:

```python
from torch.utils.checkpoint import checkpoint

class TransformerBlock(nn.Module):
    def forward(self, x, freqs_cis):
        # Usa checkpointing per risparmiare memoria
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward

        h = checkpoint(
            create_custom_forward(self.attention),
            self.attention_norm(x),
            freqs_cis
        )
        # ...
```

**Riduzione memoria:** ~40% per depth=32

#### Flash Attention

Per attention veloce:

```python
from flash_attn import flash_attn_func

def forward(self, x, freqs_cis):
    q, k, v = self.wq(x), self.wk(x), self.wv(x)

    # Flash Attention (kernel CUDA ottimizzato)
    out = flash_attn_func(
        q.half(), k.half(), v.half(),
        causal=True
    )

    return self.wo(out)
```

**Speedup:** 2-3x, memoria O(N) invece di O(N²)

### 10.6 Benchmarking

Script per misurare performance:

```python
import time
import torch

def benchmark_inference(model, tokenizer, seq_len=128, num_runs=100):
    """Measure tokens/second"""

    model.eval()
    dummy_input = torch.randint(0, 65536, (1, seq_len), device='cuda')

    # Warmup
    for _ in range(10):
        _ = model(dummy_input)

    torch.cuda.synchronize()

    # Benchmark
    start = time.time()
    for _ in range(num_runs):
        _ = model(dummy_input)
    torch.cuda.synchronize()
    end = time.time()

    # Calculate throughput
    total_tokens = num_runs * seq_len
    elapsed = end - start
    tokens_per_sec = total_tokens / elapsed

    print(f"Throughput: {tokens_per_sec:.0f} tokens/sec")
    print(f"Latency: {elapsed/num_runs*1000:.2f} ms/batch")

    return tokens_per_sec

# Uso
benchmark_inference(model, tokenizer)
```

### 10.7 Production Checklist

Prima di deployare in produzione:

**✅ Performance:**
- [ ] torch.compile abilitato
- [ ] KV cache implementato
- [ ] Batch processing configurato
- [ ] GPU warmup al startup

**✅ Reliability:**
- [ ] Error handling robusto
- [ ] Timeout su generazione
- [ ] Input validation
- [ ] Output sanitization

**✅ Monitoring:**
- [ ] Logging richieste/risposte
- [ ] Metriche latenza/throughput
- [ ] GPU utilization tracking
- [ ] Error rate alerts

**✅ Security:**
- [ ] Rate limiting
- [ ] Input length limits
- [ ] Unsafe content filtering
- [ ] API authentication

**✅ Scaling:**
- [ ] Load balancer configurato
- [ ] Auto-scaling rules
- [ ] Health checks
- [ ] Graceful shutdown

### 10.8 Cost Optimization

#### A. Batch Requests

```python
# Invece di N richieste singole
for prompt in prompts:
    response = generate(model, tokenizer, prompt)  # Lento

# Usa batch
responses = generate_batch(model, tokenizer, prompts)  # 10x faster
```

#### B. Caching Frequenti

```python
from functools import lru_cache

@lru_cache(maxsize=10000)
def cached_generate(prompt_hash):
    """Cache risposte frequenti"""
    prompt = unhash(prompt_hash)
    return generate(model, tokenizer, prompt)
```

**Risparmio:** ~90% su query ripetute

#### C. Model Distillation

Crea modello più piccolo:

```python
# Train small model to mimic large model
student = GPT(config_small)  # d12 invece di d32
teacher = GPT(config_large).eval()

for batch in data:
    # Teacher predictions (soft targets)
    with torch.no_grad():
        teacher_logits = teacher(batch)

    # Student learning
    student_logits = student(batch)
    loss = distillation_loss(student_logits, teacher_logits)
    loss.backward()
```

**Risultato:** 4x più veloce, ~95% accuracy

---

## Conclusione

### Riepilogo Completo

Abbiamo coperto tutti gli aspetti di nanochat:

1. **Tokenizer**: BPE custom in Rust, 65K vocab + 9 special token
2. **Model**: GPT moderno con RoPE, MQA, ReLU²
3. **Training**: Pipeline 5-stage (tok → base → mid → sft → rl)
4. **Data**: FineWeb-Edu streaming, task mixtures
5. **Inference**: KV cache, tool use, sampling strategies
6. **Evaluation**: CORE, MMLU, ARC, GSM8K, HumanEval
7. **UI**: CLI e Web interface
8. **Deployment**: Quantizzazione, ONNX, distributed serving
9. **Optimization**: torch.compile, Flash Attention, batching

### Prossimi Passi

**Per Imparare:**
1. Leggi il codice sorgente linea per linea
2. Modifica hyperparameter e osserva effetti
3. Implementa nuovi task di valutazione
4. Sperimenta con architetture diverse

**Per Estendere:**
1. Aggiungi più strumenti (web search, file system)
2. Implementa multi-modal (visione + testo)
3. Fine-tune su domini specifici
4. Crea dataset custom

**Per Produzione:**
1. Setup CI/CD per training automatico
2. Deploy con Kubernetes
3. Monitoring e alerting
4. A/B testing su utenti reali

### Risorse Aggiuntive

- **Codice**: github.com/karpathy/nanochat
- **Corso**: eureka-labs.org/llm101n
- **Paper Chiave**:
  - Attention Is All You Need
  - GPT-3 (Language Models are Few-Shot Learners)
  - Chinchilla (Training Compute-Optimal LLMs)
  - RoFormer (RoPE embeddings)
  - Muon Optimizer

### Note Finali

nanochat dimostra che costruire un LLM moderno è:
- **Possibile**: ~6K righe, $100, 4 ore
- **Educativo**: Codice leggibile, ben commentato
- **Pratico**: Risultati competitivi su benchmark

La chiave è comprendere i principi fondamentali, non memorizzare implementazioni complesse. Buon hacking!