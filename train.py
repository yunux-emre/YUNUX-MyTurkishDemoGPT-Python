import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import random
import re
import pandas as pd
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import GPT2LMHeadModel, GPT2Tokenizer, get_linear_schedule_with_warmup

# Ayarlar
SEED = 42
MODEL_NAME = "gpt2"
DATA_PATH = "turkish-wiki-qa-4mil.parquet"
OUTPUT_DIR = "my_gpt2_turkish_model"


BATCH_SIZE = 4  
ACCUMULATION_STEPS = 16  
MAX_LENGTH = 64  

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan cihaz: {device}")

if torch.cuda.is_available():
  print(f"Ekran Kartı Modeli: {torch.cuda.get_device_name(0)}")


def clean_text(text):
  if not isinstance(text, str):
    return ""
  text = text.strip()
  text = re.sub(r"\s+", " ", text)
  return text


class TextDataset(Dataset):

  def __init__(self, texts, tokenizer, max_length=64):
    self.texts = []
    self.tokenizer = tokenizer
    self.max_length = max_length

    for text in texts:
      text = clean_text(text)
      if len(text) < 5:
        continue
      self.texts.append(text)

  def __len__(self):
    return len(self.texts)

  def __getitem__(self, idx):
    text = self.texts[idx]
    encoding = self.tokenizer(
        text,
        truncation=True,
        max_length=self.max_length,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    input_ids = torch.tensor(encoding["input_ids"], dtype=torch.long)
    return input_ids


def collate_fn(batch, tokenizer):
  max_len = max(len(x) for x in batch)
  padded = []
  attention_mask = []

  for x in batch:
    pad_len = max_len - len(x)
    padded_ids = (
        torch.cat([
            x,
            torch.full((pad_len,), tokenizer.pad_token_id, dtype=torch.long),
        ])
        if pad_len > 0
        else x
    )

    mask = (
        torch.cat(
            [
                torch.ones(len(x), dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ]
        )
        if pad_len > 0
        else torch.ones(len(x), dtype=torch.long)
    )

    padded.append(padded_ids)
    attention_mask.append(mask)

  input_ids = torch.stack(padded)
  attention_mask = torch.stack(attention_mask)
  labels = input_ids.clone()
  labels[labels == tokenizer.pad_token_id] = -100

  return {
      "input_ids": input_ids,
      "attention_mask": attention_mask,
      "labels": labels,
  }


print("Parquet dosyası okunuyor, lütfen bekleyin...")
df = pd.read_parquet(DATA_PATH)

if "original_text" in df.columns:
  texts = df["original_text"].dropna().tolist()
elif "text" in df.columns:
  texts = df["text"].dropna().tolist()
else:
  raise ValueError(
      "Parquet içinde 'original_text' veya 'text' sütunu bulunamadı."
  )

del df

texts = [clean_text(t) for t in texts if isinstance(t, str)]
texts = [t for t in texts if len(t) > 5]

if len(texts) == 0:
  raise ValueError("Metin verisi boş.")

print(f"Toplam işlenecek metin sayısı: {len(texts)}")

split_idx = int(len(texts) * 0.9)
train_texts = texts[:split_idx]
val_texts = texts[split_idx:]

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
model.resize_token_embeddings(len(tokenizer))

# VRAM tasarrufu
model.gradient_checkpointing_enable()
model.to(device)

train_dataset = TextDataset(train_texts, tokenizer, max_length=MAX_LENGTH)
val_dataset = TextDataset(val_texts, tokenizer, max_length=MAX_LENGTH)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=lambda batch: collate_fn(batch, tokenizer),
    num_workers=2,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=lambda batch: collate_fn(batch, tokenizer),
    num_workers=2,
    pin_memory=True,
)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
num_epochs = 1
num_training_steps = (
    len(train_loader) // ACCUMULATION_STEPS
) * num_epochs
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
)

best_val_loss = float("inf")
scaler = GradScaler("cuda")

for epoch in range(num_epochs):
  model.train()
  total_loss = 0.0
  progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
  optimizer.zero_grad()

  for i, batch in enumerate(progress):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    with autocast("cuda"):
      outputs = model(
          input_ids=input_ids, attention_mask=attention_mask, labels=labels
      )
      loss = outputs.loss / ACCUMULATION_STEPS  

    scaler.scale(loss).backward()
    total_loss += loss.item() * ACCUMULATION_STEPS

    if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
      scaler.unscale_(optimizer)
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

      scale_before = scaler.get_scale()
      scaler.step(optimizer)
      scaler.update()
      scale_after = scaler.get_scale()

      if scale_before <= scale_after:
        scheduler.step()

      optimizer.zero_grad()

    progress.set_postfix(loss=round(loss.item() * ACCUMULATION_STEPS, 4))

  avg_train_loss = total_loss / len(train_loader)
  print(f"Epoch {epoch + 1} Train loss: {avg_train_loss:.4f}")

  # Doğrulama 
  model.eval()
  val_loss = 0.0
  with torch.no_grad():
    for batch in val_loader:
      input_ids = batch["input_ids"].to(device)
      attention_mask = batch["attention_mask"].to(device)
      labels = batch["labels"].to(device)

      with autocast("cuda"):
        outputs = model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        )
        val_loss += outputs.loss.item()

  avg_val_loss = val_loss / len(val_loader)
  print(f"Epoch {epoch + 1} Val loss: {avg_val_loss:.4f}")

  if avg_val_loss < best_val_loss:
    best_val_loss = avg_val_loss
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"En iyi model kaydedildi: {OUTPUT_DIR}")