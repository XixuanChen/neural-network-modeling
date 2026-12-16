# Neural Network Modeling

Eleven Python and Jupyter templates for image classification, text analysis, language generation, and PyTorch training. Pick a task below, follow the diagram, then adapt the linked code.

[Quick start](#quick-start) · [Train on reviews](#10-review-sentiment) · [Run a public LLM](#11-public-llm-chat) · [Compare output layers and losses](#outputs-and-losses) · [Connect a chat model to Python](#08-tool-calling)

## Choose a template

| What do you want to do? | Model or workflow | Code |
| :-- | :-- | :-- |
| Set a baseline for classifying digits or clothing thumbnails | [01 · Image MLP](#01-image-mlp) | [Notebook](templates/01_mlp_image_classification.ipynb) · [Python](templates/01_mlp_image_classification.py) |
| Identify objects from color, edges, and local patterns | [02 · CNN](#02-cnn) | [Notebook](templates/02_cifar10_cnn.ipynb) · [Python](templates/02_cifar10_cnn.py) |
| Sort product photos with a small labeled collection | [03 · VGG16 transfer learning](#03-vgg16-transfer-learning) | [Notebook](templates/03_vgg16_transfer_learning.ipynb) · [Python](templates/03_vgg16_transfer_learning.py) |
| Discover related terms in unlabeled support tickets | [04 · Word2Vec](#04-word2vec) | [Notebook](templates/04_word2vec_skipgram.ipynb) · [Python](templates/04_word2vec_skipgram.py) |
| Classify reviews by reading words in sequence | [05 · LSTM](#05-lstm) | [Notebook](templates/05_lstm_sentiment.ipynb) · [Python](templates/05_lstm_sentiment.py) |
| Classify feedback using context from across a review | [06 · Transformer encoder](#06-transformer-encoder) | [Notebook](templates/06_transformer_sentiment.ipynb) · [Python](templates/06_transformer_sentiment.py) |
| Compare decoding strategies, draft replies, or describe images | [07 · LLM generation](#07-llm-generation) | [Notebook](templates/07_llm_generation.ipynb) · [Python](templates/07_llm_generation.py) |
| Let a chat assistant request a calculation | [08 · Tool calling](#08-tool-calling) | [Notebook](templates/08_llm_tool_calling.ipynb) · [Python](templates/08_llm_tool_calling.py) |
| Test a training loop or resume from a checkpoint | [09 · PyTorch training](#09-pytorch-training) | [Notebook](templates/09_pytorch_reference.ipynb) · [Python](templates/09_pytorch_reference.py) |
| Train and save a review classifier from paired text files | [10 · Review sentiment](#10-review-sentiment) | [Notebook](templates/10_review_sentiment.ipynb) · [Python](templates/10_review_sentiment.py) |
| Run a public language model locally and chat across turns | [11 · Public LLM chat](#11-public-llm-chat) | [Notebook](templates/11_public_llm.ipynb) · [Python](templates/11_public_llm.py) |

## Quick start

From the repository root, install the core packages in your Python environment.

```bash
python -m pip install torch numpy
```

Run this in Python to train a small linear model on synthetic data. It needs no dataset or pretrained weights.

```python
from runpy import run_path

ref = run_path("templates/09_pytorch_reference.py")
model, optimizer, mae = ref["train_linear_example"](epochs=10)
print(f"Validation MAE = {mae:.4f}")
```

Each notebook has a matching `.py` file with VS Code `# %%` cells. The example calls are commented out so you can load the definitions without starting a training run. Set your paths and uncomment the calls you need.

- **Vision** · Install `torchvision`. Templates 01 and 02 expect local Torchvision datasets under `data/`. Template 03 loads ImageNet weights and your own image folders.
- **Text** · Use `data/corpus.txt` for 04. Install `matplotlib` and `scikit-learn` for its optional t-SNE plot. For 05 and 06, supply lists of texts and matching binary labels.
- **Generation** · Install `transformers` for 07 and 11 and `Pillow` for images. Choose checkpoints you can access and configure any required authentication outside the repository. Template 08 works with any compatible chat callback.

## Vision

Image shapes below use channels × height × width. The diagrams show a sample of the units and feature maps. Labels give the full sizes.

### 01 Image MLP

![Flatten a grayscale image into 784 values, then pass them through dense layers of 256, 128 and 64 units to predict ten classes.](docs/diagrams/01-mlp.svg)

**Start here for a baseline.** `ImageMLP` treats each pixel location as a separate feature. The default loader uses Fashion-MNIST. Pass `datasets.MNIST` to `make_loaders` for digits. For a new image size, change the first linear layer to accept channels × height × width and set `num_classes` to your label count.

### 02 CNN

![A 32 by 32 RGB image passes through three convolution and pooling blocks, producing 64 four-by-four maps and a 500-unit classifier.](docs/diagrams/02-cnn.svg)

**Use local patterns.** `CifarCNN` keeps neighboring pixels together while it learns features. For a different resolution, recalculate the classifier’s 1,024 inputs after the third pooling step. Reload the lowest-validation-loss checkpoint before calling `confusion_matrix`. Rows are true classes and columns are predictions.

### 03 VGG16 transfer learning

![Frozen VGG16 layers turn a photo into 4,096 features. The replacement linear layer is the only trainable part.](docs/diagrams/03-vgg16.svg)

**Reuse visual features.** For a product catalog, create matching `data/products/train/<category>/` and `data/products/valid/<category>/` folders. Call `make_loaders(Path("data/products"))` to override the default image folder. The number of categories determines the output width. Use `cache_features` to train the final layer repeatedly. Rebuild the cache if images, transforms, or frozen weights change.

[Back to templates](#choose-a-template)

## Text

### 04 Word2Vec

![A center word is paired with one nearby word and five sampled words. Dot products score the pairs against a shared context table.](docs/diagrams/04-skipgram.svg)

**Explore vocabulary without labels.** In “late delivery,” the model learns to raise the score for that observed pair and lower scores for sampled pairs. Save the vocabulary alongside `center_embedding.weight` so each vector stays paired with its word. The two sentiment models below learn their own embeddings.

### 05 LSTM

![Two stacked LSTM layers pass state across three words. The final valid hidden state feeds the sentiment classifier.](docs/diagrams/05-lstm.svg)

**Read in order.** For “very fast delivery,” the final state carries information from all three words. `SentimentLSTM` reads up to 200 tokens. Pass the true lengths from `encode_reviews` so the model stops at “delivery” even when the rest of the batch contains longer reviews.

### 06 Transformer encoder

![Token and position embeddings feed four attention heads and a feed-forward network with two residual paths. Masked max pooling produces one review vector.](docs/diagrams/06-transformer.svg)

**Compare words across the review.** In “very fast delivery, but the box was damaged,” attention can connect “damaged” directly to “box.” The feed-forward block expands 64 features to 128, then returns to 64. The padding mask keeps filler tokens out of attention and max pooling.

**Comparing 05 and 06?** Use the same split and training-only vocabulary. Match the token limits for a fair comparison. The defaults are 200 for the LSTM and 400 for the Transformer. Keep ID 0 for padding and ID 1 for unknown words. Pass `len(vocabulary) + 2` to either model.

[Back to templates](#choose-a-template)

## Language models

### 07 LLM generation

![A causal model predicts the next token. The loop selects one of the top candidates, appends it, and repeats until a stop condition.](docs/diagrams/07-generation.svg)

**Control how a reply is written.** Inspect candidate probabilities with `next_token_options`. In `generate_manually`, `top_k=1` picks the highest-scoring token and larger values sample among candidates. Use `chat_turn` for role-tagged messages or `describe_image` with a separate image-text pipeline.

### 08 Tool calling

![A chat reply can go straight to the user or request one Python operation. Python checks the request and sends the result or error back for a final reply.](docs/diagrams/08-tools.svg)

**Let Python handle the arithmetic.** The model can answer directly or request one multiplication or division. The host checks the function name and numeric arguments. To add an operation, update `TOOLS`, `TOOL_INSTRUCTIONS`, and the argument checks together.

<details>
<summary>Connect templates 07 and 08 for a unit price calculation</summary>

Run from the repository root with access to the configured chat model. The first call may download weights.

```python
from runpy import run_path

llm = run_path("templates/07_llm_generation.py")
tools = run_path("templates/08_llm_tool_calling.py")
model, tokenizer = llm["load_text_model"]()

def generate(messages):
    return llm["chat_turn"](model, tokenizer, messages)

question = "Use divide to find the unit price of 3 items costing $18 in total."
print(tools["answer_with_tool"](question, generate))
```

The expected unit price is **$6**. The model must emit a single tagged request such as `<tool>{"name":"divide","arguments":{"a":18,"b":3}}</tool>` to trigger the function.

</details>

## Training reference

### 09 PyTorch training

![Train a one-input linear model on 80 synthetic samples using absolute error and SGD. Evaluate on 20 held-out samples without updating weights.](docs/diagrams/09-training.svg)

**Check the training loop first.** `train_linear_example` fits a line to synthetic data. Replace the dataset and model for your project. To resume training, save the epoch and both state dictionaries with `save_checkpoint`, recreate the same model and optimizer, then call `restore_checkpoint`.

## Project walkthroughs

### 10 Review sentiment

![Aligned reviews and labels feed a classifier. The network embeds 200 positions into 400 features each, runs two LSTM layers, and classifies the final state.](docs/diagrams/10-review-sentiment.svg)

**Start with exported feedback.** The [notebook](templates/10_review_sentiment.ipynb) and [script](templates/10_review_sentiment.py) cover training, evaluation, and saving the vocabulary with the model. Put one review and its matching label on the same line number in two UTF-8 files.

| Line | `data/reviews.txt` | `data/labels.txt` |
| :-- | :-- | :-- |
| 1 | The package arrived a day early. | positive |
| 2 | The screen cracked after one use. | negative |

Include at least three usable reviews per class so every split contains both labels. Use a larger, representative sample for performance estimates. `split_reviews` reserves about 10% of each class for validation and another 10% for testing. `fit` restores the weights with the lowest validation loss.

**Which LSTM should I use?** [05](#05-lstm) packs variable-length sequences to skip padding. This workflow keeps the first 200 words and pads shorter reviews on the left so the last position always contains a word. The two models use different embedding widths and checkpoints.

<details>
<summary>Train on two files and classify a new review</summary>

```python
from runpy import run_path
import torch

reviews = run_path("templates/10_review_sentiment.py")
train, valid, test = reviews["split_reviews"](reviews["read_reviews"]("data"))
vocab = reviews["build_vocabulary"](train)
loader = reviews["make_loader"]
model = reviews["ReviewLSTM"](len(vocab) + 2)
model.to("cuda" if torch.cuda.is_available() else "cpu")
history = reviews["fit"](model, loader(train, vocab, shuffle=True), loader(valid, vocab))
print(reviews["run_epoch"](model, loader(test, vocab)))
print(reviews["predict"](model, "The package arrived early.", vocab))
```

</details>

### 11 Public LLM chat

![A chat template and tokenizer turn messages into token IDs. SmolLM2 generates new IDs, which are decoded and added to the conversation.](docs/diagrams/11-public-llm.svg)

**Run a chat model locally.** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) downloads without a login and runs on CPU or CUDA. The first run needs internet access. Use `load_model(local_only=True)` to reuse cached weights offline. This small model can produce inaccurate replies, so check its drafts.

Install `torch` and `transformers`, then run this from the repository root.

```python
from runpy import run_path

chat = run_path("templates/11_public_llm.py")
model, tokenizer = chat["load_model"]()
generate = chat["pipeline_chat"](model, tokenizer)
history = [{"role": "system", "content": "You are a helpful assistant."}]
print(chat["ask"](history, "What is customer satisfaction?", generate))
print(chat["ask"](history, "How can I measure it?", generate))
```

**Inspect the response.** In the [notebook](templates/11_public_llm.ipynb) or [script](templates/11_public_llm.py), compare `inspect_tokens` for `"good"` and `" good"`, then use `next_tokens` to rank likely continuations. Try greedy decoding and top-k sampling with `chat_turn`. For a different model, pass its ID to `load_model`. [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) requires separate access approval.

[Back to templates](#choose-a-template)

## Outputs and losses

For a batch of `B` examples and `C` classes, pass raw model outputs to the loss. Convert logits to probabilities when interpreting a prediction.

| Task | Model output | Target | Training loss | Prediction |
| :-- | :-- | :-- | :-- | :-- |
| Images · 01–03 | `[B, C]` logits | `[B]` integer class IDs | `CrossEntropyLoss` | `softmax(dim=1)` or `argmax(dim=1)` |
| Sentiment · 05, 06, 10 | `[B]` logits | `[B]` float labels, 0 or 1 | `BCEWithLogitsLoss` | `sigmoid()` ≥ 0.5 for positive |
| Regression · 09 | `[B, 1]` values | `[B, 1]` float values | `L1Loss` | Use the value directly |

[Back to templates](#choose-a-template)
