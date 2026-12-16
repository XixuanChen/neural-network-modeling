# %% [markdown]
# # LLM text and multimodal generation
#
# Inspect next-token probabilities, compare decoding strategies, or generate a response from a conversation. The examples use Llama 3.2 for text and Gemma 3 for image prompts. Choose checkpoints you can access.

# %%
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

TEXT_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
VISION_MODEL_ID = "google/gemma-3-4b-it"

# %% [markdown]
# ## Load a model and inspect next-token probabilities
#
# Use a local model directory or a Hugging Face model ID you can access. Configure any required Hugging Face authentication separately. Logits at the final position score the candidate next tokens.

# %%
def load_text_model(model_id=TEXT_MODEL_ID, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()
    return model, tokenizer


@torch.inference_mode()
def next_token_options(model, tokenizer, prompt, k=5):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    probabilities = model(**inputs).logits[0, -1].float().softmax(dim=-1)
    scores, ids = probabilities.topk(k)
    return [(tokenizer.decode([token_id]), score)
            for token_id, score in zip(ids.tolist(), scores.tolist())]


@torch.inference_mode()
def generate_manually(model, tokenizer, prompt, new_tokens=20, top_k=1):
    token_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(model.device)
    prompt_length = token_ids.size(1)

    for _ in range(new_tokens):
        logits = model(input_ids=token_ids).logits[:, -1].float()
        candidates, candidate_ids = logits.topk(top_k, dim=-1)
        # top_k=1 is greedy decoding. Larger values sample among the top candidates.
        sample = torch.multinomial(candidates.softmax(dim=-1), num_samples=1)
        next_id = candidate_ids.gather(dim=-1, index=sample)
        token_ids = torch.cat([token_ids, next_id], dim=1)
        if next_id.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(token_ids[0, prompt_length:], skip_special_tokens=True)

# %% [markdown]
# ## Chat templates and conversation history
#
# Apply the model's chat template to the list of role-tagged messages. Decode the newly generated tokens and append the reply before adding the next user message.

# %%
@torch.inference_mode()
def chat_turn(model, tokenizer, messages, max_new_tokens=128):
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    output_ids = model.generate(**encoded, max_new_tokens=max_new_tokens)
    reply_ids = output_ids[0, encoded["input_ids"].size(1):]
    return tokenizer.decode(reply_ids, skip_special_tokens=True)


# model, tokenizer = load_text_model()
# messages = [{"role": "user", "content": "Explain what a token is."}]
# reply = chat_turn(model, tokenizer, messages)
# messages.append({"role": "assistant", "content": reply})
# messages.append({"role": "user", "content": "Give one example."})
# print(chat_turn(model, tokenizer, messages))
#
# Completion pipeline alternative.
# complete = pipeline("text-generation", model=TEXT_MODEL_ID)
# print(complete("The purpose of an embedding is", max_new_tokens=40))

# %% [markdown]
# ## Multimodal generation
#
# Use a compatible image-text model and provide your own image. The message combines the image with a text instruction.

# %%
def describe_image(image_pipeline, image_path, question="Describe this image."):
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": question},
        ],
    }]
    return image_pipeline(text=messages, max_new_tokens=128)


# vision = pipeline("image-text-to-text", model=VISION_MODEL_ID)
# print(describe_image(vision, "data/example.jpg"))
