import kagglehub
import pandas as pd
import os
import numpy as np
import torch
from torch.optim import AdamW
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (AutoTokenizer,
                          AutoConfig,
                          AutoModelForCausalLM,
                          DataCollatorForLanguageModeling,
                          TrainingArguments,
                          pipeline,
                          Trainer)

dataset_path = kagglehub.dataset_download("gpreda/reddit-vaccine-myths")
filename = "reddit_vm.csv"
file_path = os.path.join(dataset_path, filename)
df = pd.read_csv(file_path)


df = df.drop(columns=["score", "id", "url", "comms_num", "created", "timestamp"])
df.dropna(subset=['body'], inplace=True)
df['text'] = df['title'] + " " + df['body']
df = df.drop(columns=["title", "body"])

train_df, temp_df = train_test_split(df, test_size = 0.2, random_state=42)

val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
test_dataset = Dataset.from_pandas(test_df)

pipe = pipeline("text-generation", model="distilbert/distilgpt2")
tokeniser = AutoTokenizer.from_pretrained("distilbert/distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilbert/distilgpt2")

tokeniser.pad_token = tokeniser.eos_token

def preprocess_function(examples):
    return tokeniser(examples["text"],padding=False, truncation=True)


tokenized_train_dataset = train_dataset.map(preprocess_function, batched=True, remove_columns=["text", "__index_level_0__"])
tokenized_val_dataset = val_dataset.map(preprocess_function, batched=True, remove_columns=["text", "__index_level_0__"])

block_size = 128
def group_texts(examples):
    concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])

    total_length = (total_length // block_size) * block_size

    result = {
        k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
        for k, t in concatenated_examples.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result


tokenised_train_dataset = tokenized_train_dataset.map(group_texts, batched=True, num_proc=4)
tokenised_val_dataset = tokenized_val_dataset.map(group_texts, batched=True, num_proc=4)

#hyperparams
data_collator = DataCollatorForLanguageModeling(tokenizer=tokeniser, mlm=False)

training_args = TrainingArguments("test-trainer",
                                  overwrite_output_dir=True,
                                  num_train_epochs=3,
                                  per_device_train_batch_size=8,
                                  per_device_eval_batch_size=8,
                                  eval_strategy="epoch",
                                  save_strategy="epoch",
                                  logging_dir="./logs_generation",
                                  report_to="none",)


#trainer
trainer = Trainer(
    model,
    training_args,
    train_dataset=tokenised_train_dataset,
    eval_dataset=tokenised_val_dataset,
    data_collator=data_collator,
    processing_class=tokeniser,
)

trainer.train()
trainer.save_model("./finetuned_model_v2")

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokeniser,
    device=0 if torch.cuda.is_available() else -1
)

prompt = "I think vaccines are"

generated_text = generator(
    prompt,
    max_new_tokens=100,
    num_return_sequences=3,
    do_sample=True,
    top_p=0.9,
    temperature=0.8
)


print("\nGenerated Reddit-style text:")
for i, result in enumerate(generated_text):
    print(f"\n--- Result {i+1} ---")
    print(result['generated_text'])
