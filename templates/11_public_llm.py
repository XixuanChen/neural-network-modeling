# %% [markdown]
# # Run a public language model locally
#
# Load an instruction-tuned model, inspect its tokens, compare decoding strategies, and carry context across turns. The default SmolLM2 checkpoint downloads without a login. After the first run, set local_only=True to reuse the cached files offline.

# %%
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

PUBLIC_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def load_model(model_id=PUBLIC_MODEL, device=None, local_only=False):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    options = {"local_files_only": local_only}
    if model_id == PUBLIC_MODEL:
        options["token"] = False
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, use_safetensors=True, **options
    )
    return model.to(device).eval(), tokenizer

# %% [markdown]
# ## Inspect tokens and next-token predictions
#
# Compare "good", " good" and "Good". Leading spaces and capitalization can change token IDs. A forward pass returns a score for every vocabulary item at each position. Only the last position predicts the next token. Normalize over the full vocabulary before selecting the most likely candidates.

# %%
def inspect_tokens(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [(i, tokenizer.decode([i])) for i in ids]


@torch.inference_mode()
def next_tokens(model, tokenizer, prompt, k=5):
    if not prompt.strip():
        raise ValueError("Supply a nonempty prompt.")
    batch = tokenizer(prompt, return_tensors="pt").to(model.device)
    logits = model(**batch).logits[0, -1].float()
    if not 1 <= k <= logits.numel():
        raise ValueError("Choose k between 1 and the vocabulary size.")
    scores, ids = logits.softmax(dim=-1).topk(k)
    return [
        {"id": i, "text": tokenizer.decode([i]), "probability": p}
        for i, p in zip(ids.tolist(), scores.tolist())
    ]

# %% [markdown]
# ## Generate one reply
#
# Use the tokenizer's chat template to mark roles. Greedy decoding chooses the highest-scoring token. Set sample=True for random sampling, with top_k=0 for the full vocabulary or top_k=5 for the five strongest candidates. Slice off the input IDs before decoding to keep the reply separate from the prompt.

# %%
def decoding_options(tokenizer, max_new_tokens, sample, top_k):
    if max_new_tokens < 1 or top_k < 0:
        raise ValueError("Use a positive token budget and a nonnegative top_k.")
    options = {"max_new_tokens": max_new_tokens, "do_sample": sample}
    if sample:
        options.update(top_k=top_k, top_p=1.0, temperature=1.0)
    if tokenizer.pad_token_id is None:
        options["pad_token_id"] = tokenizer.eos_token_id
    return options


@torch.inference_mode()
def chat_turn(model, tokenizer, messages, max_new_tokens=80, sample=False, top_k=5):
    batch = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    options = decoding_options(tokenizer, max_new_tokens, sample, top_k)
    output = model.generate(**batch, **options)
    reply_ids = output[0, batch["input_ids"].size(1):]
    return tokenizer.decode(reply_ids, skip_special_tokens=True).strip()

# %% [markdown]
# ## Reuse the conversation
#
# Store the user question and assistant reply together. The next call sends the conversation back to the model. Start with a fresh list for a different customer. Keep long conversations within the model's context window by removing old pairs or summarizing them.

# %%
def ask(history, question, generate):
    if not question.strip():
        raise ValueError("Supply a nonempty question.")
    user = {"role": "user", "content": question}
    reply = generate(history + [user])
    history.extend([user, {"role": "assistant", "content": reply}])
    return reply


def pipeline_chat(model, tokenizer, max_new_tokens=80):
    chat = pipeline("text-generation", model=model, tokenizer=tokenizer)

    def generate(messages):
        result = chat(messages, max_new_tokens=max_new_tokens, do_sample=False)
        return result[0]["generated_text"][-1]["content"].strip()

    return generate

# %% [markdown]
# ## Draft a customer satisfaction survey
#
# Run the examples below in order. The first load downloads the tokenizer and weights. To use a different instruction model, supply a compatible Hugging Face model ID or local folder. For gated weights, obtain access and authenticate separately. Keep credentials outside source files. Check drafts for accuracy before using them.

# %%
# model, tokenizer = load_model()
# print(tokenizer.vocab_size)
# for text in ("good", " good", "Good"):
#     print(repr(text), inspect_tokens(tokenizer, text))
# print(next_tokens(model, tokenizer, "The package arrived", k=3))
#
# messages = [{"role": "user", "content": "Give one example of a customer satisfaction survey question."}]
# print(chat_turn(model, tokenizer, messages))
# print(chat_turn(model, tokenizer, messages, sample=True, top_k=5))
# print(chat_turn(model, tokenizer, messages, sample=True, top_k=0))

# %%
# def generate(messages):
#     return chat_turn(model, tokenizer, messages)
#
# history = [{"role": "system", "content": "You are a helpful assistant."}]
# print(ask(history, "What is customer satisfaction?", generate))
# print(ask(history, "How can I measure it?", generate))
#
# generate = pipeline_chat(model, tokenizer)
# print(ask(history, "Give me one example of a survey question.", generate))
