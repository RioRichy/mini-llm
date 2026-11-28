# Mini LLM From Scratch
Decoder-only transformer (causal self-attention, MLP blocks, LayerNorm, positional embeddings) with a character-level tokenizer, written in PyTorch.
Trained on Tiny Shakespeare; evaluated with validation loss and perplexity.

## Run
```
pip install -r requirements.txt
python train.py
```
Prints device, parameter count, loss/perplexity every 250 steps, then generates sample text.
Note your final val perplexity and GPU/CPU for your resume.
