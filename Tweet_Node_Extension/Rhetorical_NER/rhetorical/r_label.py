from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
import math

from utils import * 
from constant import *

# --- Setup for GPU/CPU ---
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("Using CPU.")

tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
tokenizer.padding_side = "left"
tokenizer.pad_token = tokenizer.eos_token  

model = AutoModelForCausalLM.from_pretrained(
    QWEN_MODEL,
    dtype="auto",
    # dtype="torch.bfloat16",
    device_map="auto"
)
    
model.eval()

df = get_data_from_csv(TWEET_FILE_PATH)
df = df[df['language'] == 'en']
df_sample = df

total = len(df_sample)
batch_size = RHETORICAL_UPDATE_BATCH_SIZE
num_batches = math.ceil(total / batch_size)
rhetorical_style = []

texts = df_sample['text'].tolist()
processed_texts = [preprocess(text) for text in texts]

print(f"Total samples: {total}, Batch size: {batch_size}, Total batches: {num_batches}")

# 2. Iterate over the data in smaller batches
for i in range(num_batches):
    offset = i * batch_size
    tweet_batch = df_sample.iloc[offset:offset+batch_size]
    tweet_list = processed_texts[offset:offset+batch_size]

    formatted_prompts = []
    for prompt in tweet_list:
        formatted = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True
        )
        formatted_prompts.append(formatted)

    encoded_input = tokenizer(
        formatted_prompts,
        padding=True,
        truncation=True,
        return_tensors='pt',
    ).to(model.device)

    generation_config = {
        "max_new_tokens": 5,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }

    with torch.no_grad():
        outputs = model.generate(
            input_ids=encoded_input.input_ids,
            attention_mask=encoded_input.attention_mask,
            **generation_config,
        )

    output_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    output_labels = [parse_qwen_response(text) for text in output_texts]
    rhetorical_style.extend(output_labels)

    del outputs, encoded_input
    if model.device.type == 'cuda':
        torch.cuda.empty_cache()

    df_result = pd.DataFrame({
        "conversation_id": tweet_batch["conversation_id"].tolist(),
        "text": tweet_batch["text"].tolist(),
        "rhetorical_style": output_labels,
    })

    file_exists = os.path.exists(TWEET_OUTPUT_FILE_PATH)
    df_result.to_csv(TWEET_OUTPUT_FILE_PATH, mode='a', index=False, header=not file_exists)

    print(f"Batch {i+1}/{num_batches} Done!")