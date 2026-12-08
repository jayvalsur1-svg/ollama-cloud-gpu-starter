# Model selection

Set `MODEL_NAME` in the notebook or `--model` on the server/client. Start with a small model, then increase size if GPU memory allows. Tags and availability may change: check https://ollama.com/library.

| Example tag | Typical use |
|---|---|
| `qwen3.5:9b` | General chat, coding experiments, supported multimodal/tool tasks |
| `qwen3.5:4b` | Smaller general-purpose chat model |
| `llama3.1:8b` | Text generation |
| `llama3.2:3b` | Lightweight text chat |
| `gemma3:4b` | Text and supported vision tasks |
| `deepseek-r1:7b` | Reasoning experiments |
| `mistral:7b` | Text generation |
| `phi4-mini` | Smaller general-purpose model |
| `nomic-embed-text` | Embeddings only; use `/api/embed`, not chat |

An NVIDIA T4 has nominal 16 GB VRAM. Actual available memory, quantization and context affect fit; full GPU offload is not guaranteed. Check `ollama ps`, `/api/ps` and `nvidia-smi`. Start at 4096 context tokens or reduce if needed. Model sizes are not GPU-memory guarantees. Avoid cloud-only or hardware-incompatible tags for this tutorial. Different model licenses and capabilities apply. Vision, tool calling and structured outputs need model-specific support and tests; the included demo is text Q&A only.
