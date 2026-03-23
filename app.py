# -*- coding: utf-8 -*-
import streamlit as st
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import math
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
import nltk
from nltk.tokenize import word_tokenize
import json
import ssl
import requests
import os

# ── Load .env file if present (python-dotenv) ──────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, will use hardcoded key below

# ── Fix SSL on Windows ─────────────────────────────────────────────────────
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# ── NLTK downloads ─────────────────────────────────────────────────────────
for resource in ['punkt', 'punkt_tab']:
    try:
        nltk.data.find('tokenizers/' + resource)
    except LookupError:
        nltk.download(resource)

# ══════════════════════════════════════════════════════════════════════════════
# GROQ API  ──  llama-3.3-70b-versatile
# ══════════════════════════════════════════════════════════════════════════════
# Option 1: Set key directly here
# Option 2: Create a .env file with:  GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your_groq_api_key_here")
GROQ_MODEL   = "llama-3.3-70b-versatile"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPTS = {
    "default": (
        "You are Unicorn AI, a helpful assistant powered by Llama 3.3 70B on Groq. "
        "Answer clearly, concisely, and helpfully."
    ),
    "deepthink": (
        "You are Unicorn AI in DeepThink mode. Think step by step with deep reasoning. "
        "Break down complex topics, consider multiple angles, and provide thorough answers. "
        "Show your reasoning process clearly with numbered steps."
    ),
    "search": (
        "You are Unicorn AI in Search mode. Provide the most accurate, factual information. "
        "If unsure about recency, clearly state your knowledge cutoff. Organize findings clearly."
    ),
    "code": (
        "You are Unicorn AI Code mode. Help write, debug, and explain code. "
        "Always provide clean, well-commented code with explanations. Support all major languages."
    ),
}

def chat_with_groq(user_message, conversation_history=None, mode="default", file_context=""):
    """Call Groq llama-3.3-70b-versatile and return reply string."""
    if GROQ_API_KEY == "your_groq_api_key_here" or not GROQ_API_KEY:
        return ("No Groq API key found. Please set GROQ_API_KEY in your .env file "
                "or replace 'your_groq_api_key_here' in app.py with your real key from console.groq.com")

    headers = {
        "Authorization": "Bearer " + GROQ_API_KEY,
        "Content-Type": "application/json",
    }

    system_prompt = SYSTEM_PROMPTS.get(mode, SYSTEM_PROMPTS["default"])
    if file_context:
        system_prompt += "\n\nAttached file content for context:\n" + file_context

    messages = [{"role": "system", "content": system_prompt}]
    if conversation_history:
        for role, content in conversation_history:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message})

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.3 if mode == "deepthink" else 0.7,
        "stream": False,
    }

    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except requests.exceptions.Timeout:
        return "Request timed out. Please try again."
    except requests.exceptions.HTTPError:
        if resp.status_code == 401:
            return ("Invalid Groq API key. "
                    "Go to console.groq.com, create an API key (starts with gsk_), "
                    "and set it in your .env file as GROQ_API_KEY=gsk_...")
        elif resp.status_code == 429:
            return "Rate limit reached. Please wait a moment and try again."
        return "API error {}.".format(resp.status_code)
    except Exception as e:
        return "Error: " + str(e)


# ══════════════════════════════════════════════════════════════════════════════
# PyTorch Models  (LSTM / GRU / Transformer  for sentiment analysis)
# ══════════════════════════════════════════════════════════════════════════════
class ModelConfig:
    def __init__(self, model_type='lstm', vocab_size=10000, embedding_dim=128,
                 hidden_size=256, num_layers=2, num_heads=4, dropout=0.2,
                 bidirectional=False, max_seq_len=128, num_classes=2, pad_idx=0):
        self.model_type = model_type; self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim; self.hidden_size = hidden_size
        self.num_layers = num_layers; self.num_heads = num_heads
        self.dropout = dropout; self.bidirectional = bidirectional
        self.max_seq_len = max_seq_len; self.num_classes = num_classes
        self.pad_idx = pad_idx

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=config.pad_idx)
        self.pos_encoder = PositionalEncoding(config.embedding_dim, max_len=config.max_seq_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embedding_dim, nhead=config.num_heads,
            dim_feedforward=config.hidden_size, dropout=config.dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.fc = nn.Linear(config.embedding_dim, config.num_classes)
        self.dropout = nn.Dropout(config.dropout)
    def forward(self, x, mask=None):
        if mask is None:
            mask = (x != self.config.pad_idx).float()
        key_padding_mask = (mask == 0)
        x = self.embedding(x) * math.sqrt(self.config.embedding_dim)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x, src_key_padding_mask=key_padding_mask)
        mask_expanded = mask.unsqueeze(-1)
        x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        return self.fc(self.dropout(x))

class RNNModel(nn.Module):
    def __init__(self, config, rnn_type):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=config.pad_idx)
        rnn_class = nn.LSTM if rnn_type == 'lstm' else nn.GRU
        self.rnn = rnn_class(
            input_size=config.embedding_dim, hidden_size=config.hidden_size,
            num_layers=config.num_layers, batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=config.bidirectional)
        fc_in = config.hidden_size * (2 if config.bidirectional else 1)
        self.fc = nn.Linear(fc_in, config.num_classes)
        self.dropout = nn.Dropout(config.dropout)
    def forward(self, x, lengths):
        x = self.dropout(self.embedding(x))
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.rnn(packed)
        hidden_last = torch.cat((hidden[-2], hidden[-1]), dim=1) if self.config.bidirectional else hidden[-1]
        return self.fc(self.dropout(hidden_last))

def create_model(config):
    if config.model_type == 'lstm':        return RNNModel(config, 'lstm')
    elif config.model_type == 'gru':       return RNNModel(config, 'gru')
    elif config.model_type == 'transformer': return TransformerModel(config)
    raise ValueError("Unknown model: " + config.model_type)

class Vocab:
    def __init__(self, special_tokens=None):
        self.special_tokens = special_tokens or ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        self.token2idx = {t: i for i, t in enumerate(self.special_tokens)}
        self.idx2token = {i: t for t, i in self.token2idx.items()}
        self.freqs = Counter()
    def build(self, tokenized_samples, min_freq=1, max_size=None):
        for tokens in tokenized_samples:
            self.freqs.update(tokens)
        words = [w for w, f in self.freqs.items() if f >= min_freq]
        if max_size:
            words = sorted(words, key=lambda w: self.freqs[w], reverse=True)[:max_size]
        for word in words:
            if word not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[word] = idx
                self.idx2token[idx] = word
    def __len__(self): return len(self.token2idx)
    def encode(self, tokens, add_bos=False, add_eos=False):
        indices = []
        if add_bos: indices.append(self.token2idx['<BOS>'])
        for t in tokens:
            indices.append(self.token2idx.get(t, self.token2idx['<UNK>']))
        if add_eos: indices.append(self.token2idx['<EOS>'])
        return indices

def load_labeled_data(file_path):
    texts, labels = [], []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t')
            if len(parts) == 2:
                labels.append(int(parts[0]))
                texts.append(parts[1])
    return texts, labels

class LabeledTextDataset(Dataset):
    def __init__(self, texts, labels, vocab, add_bos_eos=True):
        self.texts = texts; self.labels = labels
        self.vocab = vocab; self.add_bos_eos = add_bos_eos
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        tokens = word_tokenize(self.texts[idx].lower())
        encoded = self.vocab.encode(tokens, add_bos=self.add_bos_eos, add_eos=self.add_bos_eos)
        return torch.tensor(encoded, dtype=torch.long), self.labels[idx]

def collate_labeled(batch, pad_idx):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=pad_idx)
    return padded, lengths, torch.tensor(labels)

def train_one_epoch(model, loader, optimizer, criterion, device, config):
    model.train(); total_loss = 0; all_preds, all_labels = [], []
    for batch, lengths, labels in loader:
        batch = batch.to(device); labels = labels.to(device)
        optimizer.zero_grad()
        out = model(batch, lengths) if config.model_type in ['lstm', 'gru'] else model(batch)
        loss = criterion(out, labels); loss.backward(); optimizer.step()
        total_loss += loss.item()
        _, preds = torch.max(out, dim=1)
        all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.cpu().numpy())
    return (total_loss / len(loader),
            accuracy_score(all_labels, all_preds),
            f1_score(all_labels, all_preds, average='macro', zero_division=0))

def evaluate(model, loader, criterion, device, config):
    model.eval(); total_loss = 0; all_preds, all_labels = [], []
    with torch.no_grad():
        for batch, lengths, labels in loader:
            batch = batch.to(device); labels = labels.to(device)
            out = model(batch, lengths) if config.model_type in ['lstm', 'gru'] else model(batch)
            loss = criterion(out, labels); total_loss += loss.item()
            _, preds = torch.max(out, dim=1)
            all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.cpu().numpy())
    return (total_loss / len(loader),
            accuracy_score(all_labels, all_preds),
            f1_score(all_labels, all_preds, average='macro', zero_division=0))

@st.cache_resource
def train_and_get_model():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_texts, train_labels = load_labeled_data("train.txt")
    test_texts,  test_labels  = load_labeled_data("test.txt")
    tokenized_train = [word_tokenize(t.lower()) for t in train_texts]
    vocab = Vocab(); vocab.build(tokenized_train, min_freq=1, max_size=5000)
    pad_idx = vocab.token2idx['<PAD>']
    train_loader = DataLoader(
        LabeledTextDataset(train_texts, train_labels, vocab), batch_size=32,
        shuffle=True, collate_fn=lambda b: collate_labeled(b, pad_idx))
    test_loader = DataLoader(
        LabeledTextDataset(test_texts, test_labels, vocab), batch_size=32,
        shuffle=False, collate_fn=lambda b: collate_labeled(b, pad_idx))
    config = ModelConfig(
        model_type='lstm', vocab_size=len(vocab), embedding_dim=128,
        hidden_size=256, num_layers=2, dropout=0.2, bidirectional=False,
        num_classes=len(set(train_labels)), pad_idx=pad_idx)
    model = create_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0; best_state = None
    for _ in range(5):
        train_one_epoch(model, train_loader, optimizer, criterion, device, config)
        _, acc, _ = evaluate(model, test_loader, criterion, device, config)
        if acc > best_acc:
            best_acc = acc; best_state = model.state_dict().copy()
    model.load_state_dict(best_state)
    return model, vocab, config, device


# ══════════════════════════════════════════════════════════════════════════════
# Streamlit App
# ══════════════════════════════════════════════════════════════════════════════
def main():
    st.set_page_config(page_title="Unicorn AI", page_icon="unicorn", layout="wide")

    # Load sentiment model
    model, vocab, config, device = train_and_get_model()

    # Session state
    for key, val in [("messages", []), ("groq_history", []), ("last_processed_msg", "")]:
        if key not in st.session_state:
            st.session_state[key] = val

    # ── Handle incoming query params from JS ───────────────────────────────
    params = st.query_params
    if "msg" in params and params["msg"]:
        user_text = params["msg"]
        mode      = params.get("mode", "default")
        file_ctx  = params.get("file_ctx", "")
        action    = params.get("action", "send")

        if action == "clear":
            st.session_state.messages = []
            st.session_state.groq_history = []
            st.session_state.last_processed_msg = ""
            st.query_params.clear()
            st.rerun()

        elif action == "send" and user_text != st.session_state.last_processed_msg:
            st.session_state.last_processed_msg = user_text
            with st.spinner("Llama 3.3 70B thinking..."):
                ai_reply = chat_with_groq(
                    user_text, st.session_state.groq_history, mode, file_ctx)
            st.session_state.messages.append(["user", user_text, mode])
            st.session_state.messages.append(["ai",   ai_reply,  mode])
            st.session_state.groq_history.append(("user",      user_text))
            st.session_state.groq_history.append(("assistant", ai_reply))
            st.query_params.clear()
            st.rerun()

    # Serialize messages for HTML injection
    messages_json = json.dumps(st.session_state.messages)

    # ── HTML UI ────────────────────────────────────────────────────────────
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Unicorn AI</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --sw:260px;--bg:#fff;--bdr:#e5e7eb;--bdrl:#f0f0f0;
  --tx:#111827;--txm:#6b7280;--txf:#9ca3af;
  --sf:#f9fafb;--sfh:#f3f4f6;
  --ac:#111827;--acf:#fff;
  --bl:#3b82f6;--blb:rgba(59,130,246,.08);--blbd:rgba(59,130,246,.25);
  --pu:#8b5cf6;--pub:rgba(139,92,246,.08);--pubd:rgba(139,92,246,.25);
  --gn:#10b981;--rd:#ef4444;--am:#f59e0b;
  --fn:'Inter',system-ui,sans-serif;
  --r:12px;--rs:8px;--rp:100px;--ez:.15s ease;
}
html,body{height:100%;overflow:hidden}
body{font-family:var(--fn);background:var(--bg);color:var(--tx);display:flex;font-size:14px;-webkit-font-smoothing:antialiased}

/* SIDEBAR */
.sb{width:var(--sw);min-width:var(--sw);height:100vh;border-right:1px solid var(--bdr);display:flex;flex-direction:column;padding:14px 10px;gap:10px;overflow:hidden}
.sb-top{display:flex;align-items:center;gap:8px;padding:4px 6px 8px;color:var(--txm);font-size:13px;font-weight:500;cursor:pointer;border-radius:var(--rs);transition:background var(--ez)}
.sb-top:hover{background:var(--sfh)}
.mb{margin:0 4px 2px;padding:7px 10px;background:linear-gradient(135deg,#f0fdf4,#dcfce7);border:1px solid #bbf7d0;border-radius:var(--rs);font-size:11px;color:#166534;font-weight:600;display:flex;align-items:center;gap:6px}
.mb .dot{width:6px;height:6px;background:var(--gn);border-radius:50%;animation:pulse 2s infinite;flex-shrink:0}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.ncb{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;padding:9px 16px;background:var(--ac);color:var(--acf);border:none;border-radius:var(--rs);font-family:var(--fn);font-size:13px;font-weight:500;cursor:pointer;transition:opacity var(--ez)}
.ncb:hover{opacity:.85}
.cl{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:2px}
.cl::-webkit-scrollbar{width:0}
.ci{display:flex;align-items:center;gap:8px;padding:8px 10px;border-radius:var(--rs);cursor:pointer;color:var(--txm);font-size:12px;transition:background var(--ez),color var(--ez);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ci:hover{background:var(--sfh);color:var(--tx)}
.ci.on{background:var(--sf);color:var(--tx);font-weight:500}
.sbf{padding:8px 6px 4px;border-top:1px solid var(--bdrl);font-size:10px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--txf)}

/* MAIN */
.mn{flex:1;height:100vh;display:flex;flex-direction:column;overflow:hidden}
.tb{height:52px;border-bottom:1px solid var(--bdr);display:flex;align-items:center;justify-content:space-between;padding:0 20px;flex-shrink:0}
.tbl{display:flex;align-items:center;gap:10px}
.li{width:34px;height:34px;background:#111827;border-radius:8px;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.li svg{width:18px;height:18px;color:white}
.tt{font-size:15px;font-weight:600}
.ts{font-size:11px;color:var(--txf);background:var(--sf);border:1px solid var(--bdr);border-radius:var(--rp);padding:2px 8px;font-weight:500}
.tbr{display:flex;align-items:center;gap:6px}
.ib{width:30px;height:30px;display:flex;align-items:center;justify-content:center;border:none;background:transparent;border-radius:var(--rs);color:var(--txm);cursor:pointer;transition:background var(--ez)}
.ib:hover{background:var(--sfh);color:var(--tx)}

/* MESSAGES */
.msgs{flex:1;overflow-y:auto;padding:20px 0;display:flex;flex-direction:column}
.msgs::-webkit-scrollbar{width:4px}
.msgs::-webkit-scrollbar-thumb{background:var(--bdr);border-radius:4px}
.mr{display:flex;padding:8px 20px;animation:fadeIn .2s ease}
.mr.user{justify-content:flex-end}
.mr.ai{justify-content:flex-start}
.bbl{max-width:72%;padding:10px 14px;border-radius:14px;font-size:14px;line-height:1.65;word-break:break-word}
.mr.user .bbl{background:var(--ac);color:var(--acf);border-bottom-right-radius:4px}
.mr.ai .bbl{background:var(--sf);color:var(--tx);border-bottom-left-radius:4px;border:1px solid var(--bdr)}
.mm{font-size:10px;color:var(--txf);margin-top:4px;display:flex;align-items:center;gap:5px}
.mr.user .mm{justify-content:flex-end}
.mtag{font-size:9px;font-weight:700;padding:1px 5px;border-radius:var(--rp);text-transform:uppercase;letter-spacing:.04em}
.mtag.deepthink{background:var(--pub);color:var(--pu);border:1px solid var(--pubd)}
.mtag.search{background:var(--blb);color:var(--bl);border:1px solid var(--blbd)}
.mtag.code{background:#fef3c7;color:#92400e;border:1px solid #fde68a}
.fr{font-size:11px;padding:3px 8px;border-radius:6px;margin-bottom:5px;display:inline-flex;align-items:center;gap:4px;background:rgba(255,255,255,.18)}
.mr.ai .fr{background:var(--bdrl);color:var(--txm)}
@keyframes fadeIn{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
@keyframes bounce{0%,80%,100%{transform:scale(.8);opacity:.5}40%{transform:scale(1.1);opacity:1}}
@keyframes spin{to{transform:rotate(360deg)}}

/* EMPTY STATE */
.es{flex:1;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;color:var(--txf);font-size:14px;user-select:none}
.el{width:52px;height:52px;background:var(--sf);border:1px solid var(--bdr);border-radius:13px;display:flex;align-items:center;justify-content:center;margin-bottom:2px}
.eh{font-size:12px;background:var(--sf);border:1px solid var(--bdr);border-radius:var(--rp);padding:4px 12px}
.cps{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-top:4px}
.cp{font-size:12px;background:var(--sf);border:1px solid var(--bdr);border-radius:var(--rp);padding:6px 14px;cursor:pointer;color:var(--txm);transition:all var(--ez)}
.cp:hover{background:var(--sfh);color:var(--tx);border-color:#d1d5db}

/* INPUT ZONE */
.iz{flex-shrink:0;padding:0 16px 10px;display:flex;flex-direction:column;gap:6px}
.mdb{display:none;align-items:center;gap:8px;padding:5px 12px;border-radius:var(--rs);font-size:12px;font-weight:500}
.mdb.dt{display:flex;background:var(--pub);color:var(--pu);border:1px solid var(--pubd)}
.mdb.sr{display:flex;background:var(--blb);color:var(--bl);border:1px solid var(--blbd)}
.mdb.cd{display:flex;background:#fef3c7;color:#92400e;border:1px solid #fde68a}
.mdb .xb{margin-left:auto;cursor:pointer;opacity:.5;font-size:12px}
.mdb .xb:hover{opacity:1}
.micb{display:none;align-items:center;gap:8px;padding:5px 12px;background:rgba(239,68,68,.07);border:1px solid rgba(239,68,68,.25);border-radius:var(--rs);font-size:12px;color:var(--rd)}
.micb.on{display:flex}
.rcd{width:7px;height:7px;background:var(--rd);border-radius:50%;animation:pulse 1s infinite;flex-shrink:0}
.ar{display:flex;flex-wrap:wrap;gap:4px}
.fp{display:inline-flex;align-items:center;gap:5px;background:var(--sf);border:1px solid var(--bdr);border-radius:var(--rp);padding:3px 9px 3px 7px;font-size:12px;color:var(--txm)}
.fp .x{cursor:pointer;opacity:.5;font-size:11px;margin-left:2px}
.fp .x:hover{opacity:1}
.card{background:#fff;border:1px solid var(--bdr);border-radius:var(--r);padding:12px 14px 10px;transition:border-color var(--ez),box-shadow var(--ez)}
.card:focus-within{border-color:#d1d5db;box-shadow:0 1px 8px rgba(0,0,0,.06)}
.ta{width:100%;border:none;outline:none;background:transparent;font-family:var(--fn);font-size:14px;color:var(--tx);line-height:1.6;resize:none;min-height:24px;max-height:200px;overflow-y:auto;padding-bottom:8px}
.ta::placeholder{color:var(--txf)}
.tlb{display:flex;align-items:center;justify-content:space-between;border-top:1px solid var(--bdrl);padding-top:9px;gap:6px}
.tll{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.tlr{display:flex;align-items:center;gap:5px;flex-shrink:0}
.pl{display:inline-flex;align-items:center;gap:4px;border:1px solid var(--bdr);border-radius:var(--rp);background:transparent;color:var(--txm);font-family:var(--fn);font-size:12px;font-weight:500;padding:4px 10px;cursor:pointer;transition:all var(--ez);white-space:nowrap}
.pl svg{width:12px;height:12px;flex-shrink:0}
.pl:hover{background:var(--sfh);border-color:#d1d5db;color:var(--tx)}
.pl.b{background:var(--blb);border-color:var(--blbd);color:var(--bl)}
.pl.p{background:var(--pub);border-color:var(--pubd);color:var(--pu)}
.pl.a{background:#fef3c7;border-color:#fde68a;color:#92400e}
.sq{width:28px;height:28px;display:inline-flex;align-items:center;justify-content:center;border:1px solid var(--bdr);border-radius:var(--rs);background:transparent;color:var(--txm);cursor:pointer;transition:all var(--ez);flex-shrink:0;position:relative}
.sq:hover{background:var(--sfh);border-color:#d1d5db;color:var(--tx)}
.sq svg{width:13px;height:13px;pointer-events:none}
.sq.mon{background:rgba(239,68,68,.1);border-color:rgba(239,68,68,.4);color:var(--rd)}
.sq .bdg{position:absolute;top:-4px;right:-4px;width:13px;height:13px;background:var(--bl);color:#fff;border-radius:50%;font-size:8px;font-weight:700;display:flex;align-items:center;justify-content:center;border:1.5px solid #fff}
.dv{width:1px;height:16px;background:var(--bdrl);margin:0 1px;flex-shrink:0}
.rb{display:inline-flex;align-items:center;gap:6px;background:var(--ac);color:var(--acf);border:none;border-radius:var(--rs);font-family:var(--fn);font-size:13px;font-weight:500;padding:6px 16px;cursor:pointer;transition:opacity var(--ez);white-space:nowrap}
.rb:hover{opacity:.85}
.rb:active{transform:scale(.97)}
.rb.busy{opacity:.6;cursor:not-allowed}
.sp{display:inline-block;width:10px;height:10px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite}
.ft{display:flex;align-items:center;justify-content:space-between;padding:0 2px 2px;font-size:11px;color:var(--txf)}

/* DROPDOWNS */
.dp{display:none;position:absolute;background:#fff;border:1px solid var(--bdr);border-radius:var(--r);box-shadow:0 4px 24px rgba(0,0,0,.1);z-index:100;overflow:hidden}
.dp.open{display:block}
#tdp{bottom:calc(100% + 6px);left:0;min-width:250px;padding:6px}
#cdp{bottom:calc(100% + 6px);right:0;min-width:255px;padding:10px}
.di{display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:var(--rs);cursor:pointer;transition:background var(--ez)}
.di:hover{background:var(--sfh)}
.dic{width:28px;height:28px;border-radius:var(--rs);display:flex;align-items:center;justify-content:center;flex-shrink:0}
.di svg{width:14px;height:14px;flex-shrink:0}
.dn{font-size:13px;font-weight:500;color:var(--tx)}
.dd{font-size:11px;color:var(--txf);margin-top:1px}
.ddv{height:1px;background:var(--bdrl);margin:4px 0}
.ct{font-size:11px;font-weight:600;color:var(--txm);text-transform:uppercase;letter-spacing:.05em;margin-bottom:6px}
.cti{display:flex;align-items:center;gap:8px;padding:7px 8px;border-radius:var(--rs);cursor:pointer;font-size:12px;color:var(--txm);transition:background var(--ez)}
.cti:hover{background:var(--sfh);color:var(--tx)}
.cti svg{width:13px;height:13px;flex-shrink:0}
.izw{position:relative}
</style>
</head>
<body>

<!-- SIDEBAR -->
<aside class="sb">
  <div class="sb-top">
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" width="15" height="15"><path d="M2 4h12M2 8h8M2 12h10"/></svg>
    Chat History
  </div>
  <div class="mb"><span class="dot"></span>llama-3.3-70b-versatile</div>
  <button class="ncb" onclick="newChat()">
    <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" width="13" height="13"><line x1="8" y1="2" x2="8" y2="14"/><line x1="2" y1="8" x2="14" y2="8"/></svg>
    New Chat
  </button>
  <div class="cl" id="chatList">
    <div class="ci on">
      <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" width="13" height="13"><path d="M14 10.5a2 2 0 0 1-2 2H4.5L2 14.5V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v6.5z"/></svg>
      New Chat
    </div>
  </div>
  <div class="sbf">Unicorn AI V2.0 &bull; Groq</div>
</aside>

<!-- MAIN -->
<main class="mn">
  <header class="tb">
    <div class="tbl">
      <div class="li">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 2l3.5 6.5L22 10l-5 5 1 7-6-3.5L6 22l1-7-5-5 6.5-1.5L12 2z"/></svg>
      </div>
      <span class="tt">Unicorn AI</span>
      <span class="ts">Groq &bull; Llama 3.3 70B</span>
    </div>
    <div class="tbr">
      <button class="ib" title="Clear chat" onclick="clearChat()">
        <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" width="15" height="15"><path d="M2 4h12M5 4V2.5h6V4M6 7v5M10 7v5M3 4l1 9.5h8L13 4"/></svg>
      </button>
    </div>
  </header>

  <div class="msgs" id="msgs">
    <div class="es" id="es">
      <div class="el">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" width="26" height="26"><path d="M12 2l3.5 6.5L22 10l-5 5 1 7-6-3.5L6 22l1-7-5-5 6.5-1.5L12 2z"/></svg>
      </div>
      How can I help you today?
      <div class="eh">llama-3.3-70b-versatile via Groq</div>
      <div class="cps">
        <div class="cp" onclick="useSug('Explain quantum computing simply')">Explain quantum computing</div>
        <div class="cp" onclick="useSug('Write a Python hello world program')">Write Python code</div>
        <div class="cp" onclick="useSug('What are the latest AI trends in 2024?')">AI trends</div>
        <div class="cp" onclick="useSug('Help me debug my code')">Debug code</div>
      </div>
    </div>
  </div>

  <!-- INPUT ZONE -->
  <div class="iz">
    <div class="ar" id="ar"></div>
    <div class="mdb" id="mdb">
      <svg id="mdi" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" width="13" height="13"></svg>
      <span id="mdt"></span>
      <span class="xb" onclick="deactivateMode()">x</span>
    </div>
    <div class="micb" id="micb">
      <span class="rcd"></span> Listening... speak now (click mic again to stop)
    </div>

    <div class="izw">
      <!-- Tools dropdown -->
      <div class="dp" id="tdp">
        <div class="di" onclick="activateMode('code');closeDp('tdp')">
          <div class="dic" style="background:#fef3c7">
            <svg viewBox="0 0 16 16" fill="none" stroke="#92400e" stroke-width="1.5"><polyline points="4,5 1,8 4,11"/><polyline points="12,5 15,8 12,11"/><line x1="9" y1="3" x2="7" y2="13"/></svg>
          </div>
          <div><div class="dn">Code Interpreter</div><div class="dd">Write, debug and explain code</div></div>
        </div>
        <div class="di" onclick="activateMode('search');closeDp('tdp')">
          <div class="dic" style="background:var(--blb)">
            <svg viewBox="0 0 16 16" fill="none" stroke="var(--bl)" stroke-width="1.5"><circle cx="6.5" cy="6.5" r="4.5"/><line x1="10" y1="10" x2="14" y2="14"/></svg>
          </div>
          <div><div class="dn">Search Mode</div><div class="dd">Optimized for factual information</div></div>
        </div>
        <div class="di" onclick="activateMode('deepthink');closeDp('tdp')">
          <div class="dic" style="background:var(--pub)">
            <svg viewBox="0 0 16 16" fill="none" stroke="var(--pu)" stroke-width="1.5"><circle cx="8" cy="8" r="6"/><circle cx="8" cy="8" r="2.2"/><path d="M8 2v1.4M8 12.6V14M2 8h1.4M12.6 8H14"/></svg>
          </div>
          <div><div class="dn">DeepThink Mode</div><div class="dd">Step-by-step deep reasoning</div></div>
        </div>
        <div class="ddv"></div>
        <div class="di" onclick="document.getElementById('fi').click();closeDp('tdp')">
          <div class="dic" style="background:var(--sf)">
            <svg viewBox="0 0 16 16" fill="none" stroke="var(--txm)" stroke-width="1.5"><path d="M9 1H4a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V5L9 1z"/><path d="M9 1v4h4"/></svg>
          </div>
          <div><div class="dn">Attach File</div><div class="dd">Upload text/code as context</div></div>
        </div>
        <div class="di" onclick="sendClear()">
          <div class="dic" style="background:var(--sf)">
            <svg viewBox="0 0 16 16" fill="none" stroke="var(--txm)" stroke-width="1.5"><path d="M2 4h12M5 4V2.5h6V4M6 7v5M10 7v5M3 4l1 9.5h8L13 4"/></svg>
          </div>
          <div><div class="dn">Clear Memory</div><div class="dd">Reset conversation history</div></div>
        </div>
      </div>

      <!-- Context dropdown -->
      <div class="dp" id="cdp">
        <div class="ct">Insert context</div>
        <div class="cti" onclick="insCtx('Today is '+new Date().toDateString()+'. ');closeDp('cdp')">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="1" y="2" width="14" height="13" rx="1"/><line x1="1" y1="6" x2="15" y2="6"/><line x1="5" y1="2" x2="5" y2="6"/><line x1="11" y1="2" x2="11" y2="6"/></svg>
          Insert today's date
        </div>
        <div class="cti" onclick="insCtx('Please respond in bullet points. ');closeDp('cdp')">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><line x1="5" y1="4" x2="14" y2="4"/><line x1="5" y1="8" x2="14" y2="8"/><line x1="5" y1="12" x2="14" y2="12"/><circle cx="2.5" cy="4" r="1" fill="currentColor"/><circle cx="2.5" cy="8" r="1" fill="currentColor"/><circle cx="2.5" cy="12" r="1" fill="currentColor"/></svg>
          Use bullet points
        </div>
        <div class="cti" onclick="insCtx('Explain as if I am a beginner. ');closeDp('cdp')">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="6.5"/><line x1="8" y1="7" x2="8" y2="11"/><circle cx="8" cy="5" r=".5" fill="currentColor"/></svg>
          Explain for beginners
        </div>
        <div class="cti" onclick="insCtx('Include code examples. ');closeDp('cdp')">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="4,5 1,8 4,11"/><polyline points="12,5 15,8 12,11"/><line x1="9" y1="3" x2="7" y2="13"/></svg>
          Include code examples
        </div>
        <div class="cti" onclick="insCtx('Summarize in 3 sentences. ');closeDp('cdp')">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><line x1="2" y1="4" x2="14" y2="4"/><line x1="2" y1="8" x2="10" y2="8"/><line x1="2" y1="12" x2="7" y2="12"/></svg>
          Summarize in 3 sentences
        </div>
      </div>

      <div class="card">
        <textarea id="ta" class="ta" placeholder="Ask Llama 3.3 70B anything... (Enter to send)" rows="1"></textarea>
        <div class="tlb">
          <div class="tll">
            <button class="pl" id="tb" onclick="togDp('tdp','tb','b')">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="1.5" y="1.5" width="5" height="5" rx="1"/><rect x="9.5" y="1.5" width="5" height="5" rx="1"/><rect x="1.5" y="9.5" width="5" height="5" rx="1"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/></svg>
              Tools
            </button>
            <div class="dv"></div>
            <button class="pl" id="dtb" onclick="togMode('deepthink','dtb','p')">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="6"/><circle cx="8" cy="8" r="2.2"/><path d="M8 2v1.4M8 12.6V14M2 8h1.4M12.6 8H14"/></svg>
              DeepThink
            </button>
            <button class="pl" id="srb" onclick="togMode('search','srb','b')">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="6.5" cy="6.5" r="4.5"/><line x1="10" y1="10" x2="14" y2="14"/></svg>
              Search
            </button>
          </div>
          <div class="tlr">
            <button class="sq" id="atb" title="Attach file" onclick="document.getElementById('fi').click()">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M13.5 7.8L7.1 14.2a4 4 0 0 1-5.66-5.66L8.3 1.7a2.5 2.5 0 0 1 3.54 3.54L5.18 11.9a1 1 0 0 1-1.41-1.41L10 4.25"/></svg>
            </button>
            <input type="file" id="fi" style="display:none" multiple accept=".txt,.md,.py,.js,.ts,.html,.css,.json,.csv" onchange="handleFiles(this)"/>
            <button class="sq" id="micbtn" title="Voice input (Chrome/Edge)" onclick="togMic()">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="5.5" y="1.5" width="5" height="8" rx="2.5"/><path d="M2.5 8a5.5 5.5 0 0 0 11 0"/><line x1="8" y1="13.5" x2="8" y2="15"/><line x1="5.5" y1="15" x2="10.5" y2="15"/></svg>
            </button>
            <button class="sq" id="ctxb" title="Insert context snippets" onclick="togDp('cdp','ctxb','b')">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="6.5"/><line x1="8" y1="5" x2="8" y2="11"/><line x1="5" y1="8" x2="11" y2="8"/></svg>
            </button>
            <button class="rb" id="rb" onclick="send()">
              Run <kbd>&#8629;</kbd>
            </button>
          </div>
        </div>
      </div>
    </div>

    <div class="ft">
      <span style="font-weight:600;text-transform:uppercase;letter-spacing:.04em">Groq &bull; Llama 3.3 70B</span>
      <span>Unicorn AI can make mistakes. Verify important information.</span>
      <span id="tok">2 tokens</span>
    </div>
  </div>
</main>

<script>
// Inject messages from Python session state
var MSGS = __MESSAGES_JSON_PLACEHOLDER__;

var ta     = document.getElementById('ta');
var msgDiv = document.getElementById('msgs');
var esEl   = document.getElementById('es');
var clEl   = document.getElementById('chatList');
var arEl   = document.getElementById('ar');
var rbEl   = document.getElementById('rb');
var mdbEl  = document.getElementById('mdb');
var micbEl = document.getElementById('micb');

var atts   = [];      // [{name,content}]
var sess   = [{id:1,title:'New Chat'}];
var actId  = 1;
var busy   = false;
var mode   = 'default';
var recog  = null;
var micOn  = false;

// Render existing messages on load
(function(){
  if(MSGS && MSGS.length>0){
    esEl.style.display='none';
    MSGS.forEach(function(m){ addMsg(m[0],m[1],m[2]||'default',[]); });
  }
})();

// Textarea auto-grow
ta.addEventListener('input',function(){
  this.style.height='auto';
  this.style.height=Math.min(this.scrollHeight,200)+'px';
  updTok();
});
ta.addEventListener('keydown',function(e){
  if(e.key==='Enter'&&!e.shiftKey&&!e.altKey&&!e.ctrlKey&&!e.metaKey){e.preventDefault();send();}
  if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();send();}
});
function updTok(){
  var w=ta.value.trim().split(/\s+/).filter(Boolean).length;
  document.getElementById('tok').textContent=Math.max(2,Math.round(w*1.3)+2)+' tokens';
}

function useSug(t){ta.value=t;ta.style.height='auto';ta.style.height=Math.min(ta.scrollHeight,200)+'px';updTok();send();}

// ══════════════════════════════════════════════════════════════════
// SEND  —  navigate parent Streamlit URL with query params
// This is the ONLY reliable way to pass data from components.html
// to Python: set window.parent.location.href with ?msg=...
// ══════════════════════════════════════════════════════════════════
function send(){
  if(busy) return;
  var text=ta.value.trim();
  if(!text && atts.length===0) return;

  var fctx=atts.map(function(a){return '--- '+a.name+' ---\n'+a.content;}).join('\n\n');
  var fnames=atts.map(function(a){return a.name;});

  esEl.style.display='none';
  addMsg('user',text,mode,fnames);
  saveTitle(text);

  ta.value=''; ta.style.height='auto';
  atts=[]; renderAtts(); updTok();
  setBusy(true);

  // Navigate parent window URL — triggers Streamlit query_params rerun
  try{
    var url=new URL(window.parent.location.href);
    url.searchParams.set('msg', text);
    url.searchParams.set('mode', mode);
    url.searchParams.set('action','send');
    if(fctx) url.searchParams.set('file_ctx', fctx.slice(0,2000));
    window.parent.location.href=url.toString();
  }catch(err){
    // Fallback: try direct assignment
    var base=window.parent.location.href.split('?')[0];
    window.parent.location.href=base+'?msg='+encodeURIComponent(text)+'&mode='+mode+'&action=send';
  }
}

function sendClear(){
  closeDp('tdp');
  try{
    var url=new URL(window.parent.location.href);
    url.searchParams.set('msg','__clear__');
    url.searchParams.set('action','clear');
    window.parent.location.href=url.toString();
  }catch(err){
    var base=window.parent.location.href.split('?')[0];
    window.parent.location.href=base+'?msg=__clear__&action=clear';
  }
}

function setBusy(s){
  busy=s;
  if(s){rbEl.classList.add('busy');rbEl.innerHTML='<span class="sp"></span> Sending...';}
  else{rbEl.classList.remove('busy');rbEl.innerHTML='Run <kbd>&#8629;</kbd>';}
}

// ── Append message bubble ──────────────────────────────────────────────────
function addMsg(role,text,m,fnames){
  var row=document.createElement('div'); row.className='mr '+role;
  var bbl=document.createElement('div'); bbl.className='bbl';
  if(fnames&&fnames.length){
    fnames.forEach(function(n){
      var f=document.createElement('div'); f.className='fr';
      f.innerHTML='<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" width="11" height="11"><path d="M9 1H4a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V5L9 1z"/><path d="M9 1v4h4"/></svg>'+n;
      bbl.appendChild(f);
    });
  }
  var sp=document.createElement('span'); sp.style.whiteSpace='pre-wrap'; sp.textContent=text; bbl.appendChild(sp);
  var mm=document.createElement('div'); mm.className='mm';
  if(m&&m!=='default'){var tag=document.createElement('span');tag.className='mtag '+m;tag.textContent={deepthink:'DeepThink',search:'Search',code:'Code'}[m]||m;mm.appendChild(tag);}
  var ts=document.createElement('span');
  var now=new Date();
  ts.textContent=(role==='ai'?'Llama 3.3 70B  ':'')+now.getHours().toString().padStart(2,'0')+':'+now.getMinutes().toString().padStart(2,'0');
  mm.appendChild(ts); bbl.appendChild(mm); row.appendChild(bbl); msgDiv.appendChild(row);
  msgDiv.scrollTop=msgDiv.scrollHeight;
}

// ── Modes ──────────────────────────────────────────────────────────────────
var mcfg={
  deepthink:{label:'DeepThink ON — Step-by-step reasoning',cls:'dt',btn:'dtb',pc:'p',
    ic:'<circle cx="8" cy="8" r="6"/><circle cx="8" cy="8" r="2.2"/><path d="M8 2v1.4M8 12.6V14M2 8h1.4M12.6 8H14"/>',
    ph:'Ask a complex question — DeepThink will reason step by step...'},
  search:{label:'Search Mode ON — Factual information',cls:'sr',btn:'srb',pc:'b',
    ic:'<circle cx="6.5" cy="6.5" r="4.5"/><line x1="10" y1="10" x2="14" y2="14"/>',
    ph:'Search for factual information...'},
  code:{label:'Code Mode ON — Write, debug and explain code',cls:'cd',btn:null,pc:'a',
    ic:'<polyline points="4,5 1,8 4,11"/><polyline points="12,5 15,8 12,11"/><line x1="9" y1="3" x2="7" y2="13"/>',
    ph:'Describe what to build or paste your code...'},
};
function activateMode(m){
  mode=m; var c=mcfg[m]; if(!c)return;
  ['dtb','srb'].forEach(function(id){var b=document.getElementById(id);if(b)b.className='pl';});
  if(c.btn){var b=document.getElementById(c.btn);if(b)b.classList.add(c.pc);}
  mdbEl.className='mdb '+c.cls;
  document.getElementById('mdi').innerHTML=c.ic;
  document.getElementById('mdt').textContent=c.label;
  ta.placeholder=c.ph; ta.focus();
}
function deactivateMode(){
  mode='default';
  ['dtb','srb'].forEach(function(id){var b=document.getElementById(id);if(b)b.className='pl';});
  mdbEl.className='mdb'; ta.placeholder='Ask Llama 3.3 70B anything... (Enter to send)';
}
function togMode(m,bid,cls){
  if(mode===m){deactivateMode();return;}
  activateMode(m);
}

// ── Dropdowns ──────────────────────────────────────────────────────────────
function togDp(did,bid,ac){
  var dp=document.getElementById(did);
  var isOpen=dp.classList.contains('open');
  ['tdp','cdp'].forEach(function(id){document.getElementById(id).classList.remove('open');});
  ['tb','ctxb'].forEach(function(id){var b=document.getElementById(id);if(b)b.classList.remove('b','p');});
  if(!isOpen){dp.classList.add('open');var b=document.getElementById(bid);if(b)b.classList.add(ac);}
}
function closeDp(id){
  document.getElementById(id).classList.remove('open');
  if(id==='tdp'){var b=document.getElementById('tb');if(b)b.classList.remove('b');}
  if(id==='cdp'){var b=document.getElementById('ctxb');if(b)b.classList.remove('b');}
}
document.addEventListener('click',function(e){
  [{d:'tdp',b:'tb'},{d:'cdp',b:'ctxb'}].forEach(function(p){
    var dp=document.getElementById(p.d), btn=document.getElementById(p.b);
    if(dp.classList.contains('open')&&!dp.contains(e.target)&&btn&&!btn.contains(e.target)) closeDp(p.d);
  });
});

// ── Mic (Speech Recognition — Chrome/Edge only) ───────────────────────────
function togMic(){
  if(!('webkitSpeechRecognition'in window)&&!('SpeechRecognition'in window)){
    alert('Voice input requires Chrome or Edge browser.'); return;
  }
  micOn?stopMic():startMic();
}
function startMic(){
  var SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  recog=new SR(); recog.continuous=true; recog.interimResults=true; recog.lang='en-US';
  var base=ta.value;
  recog.onresult=function(ev){
    var t=''; for(var i=ev.resultIndex;i<ev.results.length;i++) t+=ev.results[i][0].transcript;
    ta.value=base+(base?' ':'')+t;
    ta.style.height='auto'; ta.style.height=Math.min(ta.scrollHeight,200)+'px'; updTok();
  };
  recog.onerror=function(){stopMic();};
  recog.onend=function(){if(micOn) recog.start();};
  recog.start(); micOn=true;
  document.getElementById('micbtn').classList.add('mon');
  micbEl.classList.add('on');
}
function stopMic(){
  if(recog){recog.stop();recog=null;}
  micOn=false;
  document.getElementById('micbtn').classList.remove('mon');
  micbEl.classList.remove('on');
}

// ── File attach ───────────────────────────────────────────────────────────
function handleFiles(inp){
  Array.from(inp.files).forEach(function(file){
    var r=new FileReader();
    r.onload=function(e){atts.push({name:file.name,content:e.target.result.slice(0,8000)});renderAtts();};
    r.readAsText(file);
  });
  inp.value='';
}
function renderAtts(){
  arEl.innerHTML='';
  atts.forEach(function(a,i){
    var p=document.createElement('div'); p.className='fp';
    p.innerHTML='<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" width="11" height="11"><path d="M9 1H4a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V5L9 1z"/><path d="M9 1v4h4"/></svg>'+
      a.name+'<span class="x" onclick="rmFile('+i+')">x</span>';
    arEl.appendChild(p);
  });
  var bdg=document.querySelector('#atb .bdg');
  if(atts.length===0){if(bdg)bdg.remove();}
  else{
    if(!bdg){bdg=document.createElement('span');bdg.className='bdg';document.getElementById('atb').appendChild(bdg);}
    bdg.textContent=atts.length;
  }
}
function rmFile(i){atts.splice(i,1);renderAtts();}

// ── Context insert ────────────────────────────────────────────────────────
function insCtx(t){
  var cur=ta.value.trim();
  ta.value=cur?cur+' '+t:t;
  ta.style.height='auto'; ta.style.height=Math.min(ta.scrollHeight,200)+'px'; updTok(); ta.focus();
}

// ── Chat sessions ─────────────────────────────────────────────────────────
function saveTitle(text){
  var s=sess.find(function(x){return x.id===actId;});
  if(s&&s.title==='New Chat'&&text){s.title=text.slice(0,26)+(text.length>26?'...':'');renderSess();}
}
function newChat(){
  if(micOn) stopMic();
  var id=Date.now(); sess.push({id:id,title:'New Chat'}); actId=id;
  msgDiv.innerHTML=''; msgDiv.appendChild(esEl); esEl.style.display='flex';
  atts=[]; renderAtts(); deactivateMode(); renderSess(); ta.focus();
}
function renderSess(){
  clEl.innerHTML='';
  sess.slice().reverse().forEach(function(s){
    var item=document.createElement('div');
    item.className='ci'+(s.id===actId?' on':'');
    item.innerHTML='<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" width="13" height="13"><path d="M14 10.5a2 2 0 0 1-2 2H4.5L2 14.5V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v6.5z"/></svg>'+s.title;
    item.onclick=function(){actId=s.id;renderSess();};
    clEl.appendChild(item);
  });
}
function clearChat(){
  msgDiv.innerHTML=''; msgDiv.appendChild(esEl); esEl.style.display='flex';
  atts=[]; renderAtts();
}

ta.focus();
</script>
</body>
</html>
""".replace("__MESSAGES_JSON_PLACEHOLDER__", messages_json)

    import streamlit.components.v1 as components
    components.html(html_content, height=820, scrolling=False)


if __name__ == "__main__":
    main()