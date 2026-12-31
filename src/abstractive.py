"""Abstractive summarization with pretrained seq2seq transformers.

Models to compare (all on Hugging Face):
  - facebook/bart-large-cnn   (general-domain, zero-shot baseline)
  - t5-small / google/flan-t5-base  (fine-tune; fits on a free Colab GPU)
  - allenai/led-base-16384    (long input, for full ACI-Bench dialogues)
  - optional: a clinical model, e.g. GanjinZero/biobart-base
"""
import torch
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                          DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)
from datasets import Dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load(model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(DEVICE)
    return tok, model

@torch.no_grad()
def generate(tok, model, texts, prefix="", max_in=1024, max_out=200,
             num_beams=4, batch_size=8):
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", truncation=True,
                  max_length=max_in, padding=True).to(DEVICE)
        ids = model.generate(**enc, max_length=max_out, num_beams=num_beams,
                             no_repeat_ngram_size=3, early_stopping=True)
        outs += tok.batch_decode(ids, skip_special_tokens=True)
    return outs

def finetune(model_name, train_df, valid_df, out_dir, prefix="summarize: ",
             max_in=512, max_out=128, epochs=3, lr=3e-5, bs=4):
    tok, model = load(model_name)

    def prep(batch):
        x = tok([prefix + s for s in batch["source"]], max_length=max_in,
                truncation=True)
        x["labels"] = tok(text_target=batch["reference"], max_length=max_out,
                          truncation=True)["input_ids"]
        return x

    tr = Dataset.from_pandas(train_df[["source", "reference"]]).map(
        prep, batched=True, remove_columns=["source", "reference"])
    va = Dataset.from_pandas(valid_df[["source", "reference"]]).map(
        prep, batched=True, remove_columns=["source", "reference"])
    args = Seq2SeqTrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=bs, per_device_eval_batch_size=bs,
        eval_strategy="epoch", save_strategy="no", logging_steps=50,
        fp16=torch.cuda.is_available(), report_to="none")
    Seq2SeqTrainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                   data_collator=DataCollatorForSeq2Seq(tok, model=model)).train()
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return tok, model
