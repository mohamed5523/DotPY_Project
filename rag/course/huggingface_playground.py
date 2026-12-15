"""
Session 3 · DotPy LLM Track
Hugging Face playground — pipelines and a mini fine-tune.
    pip install transformers datasets accelerate torch
"""
from transformers import pipeline

# ------------------------------------------------------------------
# 1. Zero-config pipelines
# ------------------------------------------------------------------
sentiment = pipeline("sentiment-analysis")   # downloads a small distilbert
print(sentiment("I absolutely loved this course."))
print(sentiment("This was a total waste of my time."))

generator = pipeline("text-generation", model="gpt2", max_new_tokens=30)
print(generator("Once upon a time in a small AI classroom"))

zshot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
labels = ["politics", "sports", "AI", "cooking"]
print(zshot("Transformers made large language models possible.", candidate_labels=labels))

# ------------------------------------------------------------------
# 2. Manual: tokenizer + model
# ------------------------------------------------------------------
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(model_name)
mdl = AutoModelForSequenceClassification.from_pretrained(model_name)

inp = tok("This session is very interesting", return_tensors="pt")
with torch.no_grad():
    logits = mdl(**inp).logits
probs = torch.softmax(logits, dim=-1)
labels = mdl.config.id2label
print({labels[i]: probs[0, i].item() for i in range(len(labels))})


# ------------------------------------------------------------------
# 3. Mini fine-tune — 20 lines, trains in seconds on CPU
# ------------------------------------------------------------------
from datasets import Dataset
from transformers import TrainingArguments, Trainer

data = {
    "text": [
        "the food was delicious and fresh",
        "excellent service and cozy atmosphere",
        "waited 45 minutes for a cold burger",
        "rude staff and overpriced menu",
    ] * 25,
    "label": [1, 1, 0, 0] * 25,
}
ds = Dataset.from_dict(data)
def tokz(b): return tok(b["text"], padding="max_length", truncation=True, max_length=32)
ds = ds.map(tokz, batched=True)
ds = ds.train_test_split(test_size=0.2)

args = TrainingArguments(
    output_dir="./ft_out",
    num_train_epochs=1,
    per_device_train_batch_size=8,
    logging_steps=5,
    report_to=[],
)
trainer = Trainer(model=mdl, args=args,
                  train_dataset=ds["train"], eval_dataset=ds["test"])
trainer.train()
print(trainer.evaluate())
