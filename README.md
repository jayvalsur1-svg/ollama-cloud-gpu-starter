# Run open-weight LLMs with Ollama

**A practical tutorial by Jay Valsur** — Google Colab T4, configurable models, optional secure ngrok access, and a LangChain document Q&A demo.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jayvalsur1-svg/ollama-cloud-gpu-starter/blob/main/notebooks/01_colab_t4.ipynb)

## Choose your setup

| Mode | Where the model runs | Where the client runs | ngrok? |
|---|---|---|---|
| A: Colab interactive | Managed Colab GPU | Same notebook | No |
| B: Local inference | Your own computer | Same computer | No |
| C: Remote inference | GPU host that permits remote serving | Your computer | Yes, optional |

Managed Colab is for interactive notebook work; its FAQ restricts remote proxies and unrelated web services. Do not use the remote gateway as a way around Colab restrictions or runtime limits. No artificial heartbeat or guaranteed runtime is included. See https://research.google.com/colaboratory/faq.html.

## A. Google Colab (T4)

1. Visit https://colab.research.google.com/ and upload `notebooks/01_colab_t4.ipynb` (File > Upload notebook).
2. Runtime > Change runtime type > T4 GPU, if available.
3. Run cells in order. Change `MODEL_NAME` to an Ollama library tag to switch models. See [Model selection](#model-selection).
4. Verify offload with `ollama ps` and `nvidia-smi`. Run the chat and LangChain Q&A cells. Optional embedding example included.
5. Run the cleanup cell when finished, then disconnect the runtime.

The notebook is self-contained; no GitHub clone or ngrok account is needed for this mode.

## B. Local computer (or authorized GPU host, no tunnel)

Install Ollama from https://ollama.com/download. On Linux, follow the official installation instructions. Check GPU drivers and `ollama --version`. Install Python 3.11+ and dependencies from this folder:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start Ollama (`ollama serve` if not already running), then in another terminal:

```bash
ollama pull qwen3.5:9b
ollama ps
python client/demo_rag.py --model qwen3.5:9b
```

The client uses the local `http://127.0.0.1:11434/v1` endpoint. The first request loads the model; run `ollama ps` again during or after inference.

## C. Access an authorized remote GPU host via ngrok

### What you need

- A GPU host where you are authorized to run Ollama and expose an API; network egress to ngrok must be allowed.
- Ollama installed on that host, with sufficient RAM, disk and VRAM for your chosen model.
- Python 3.11+ and `pip install -r requirements.txt` on the host and client.
- An ngrok account: https://dashboard.ngrok.com/signup
- Your **ngrok authtoken**: https://dashboard.ngrok.com/get-started/your-authtoken (not an ngrok management API key). Account/plan limits apply.

No model or Python application runs inside ngrok itself. ngrok's agent runs on the GPU host and forwards HTTPS traffic to a local service. Your PC needs only the public URL, model name and gateway API key.

### Credentials and connectivity

Create your ngrok account, complete any required account verification, and copy your authtoken from the dashboard. `pyngrok` installs/manages the ngrok agent automatically. No separate CLI installation is necessary.

| Item | Purpose | Secret? |
|---|---|---|
| ngrok account authtoken | Authorizes the agent to create a tunnel | Yes; GPU host only |
| Gateway API key | Authorizes inference requests | Yes; GPU host and trusted client |
| HTTPS URL | Address of the API | Not a substitute for authentication |
| Model name | Selects the loaded model | No |

### Run on the GPU host

```bash
python server/remote_server.py --model qwen3.5:9b --context 4096 --tunnel
```

Enter your ngrok authtoken when prompted (hidden input). The script starts/reuses Ollama on port **11434**, downloads and preloads the model, and exposes an authenticated FastAPI gateway on port **8000** via ngrok. Copy the printed HTTPS base URL (ends in `/v1`) and generated private gateway API key. Do not publish them together. The ngrok authtoken is not the API key used by your client.

You can alternatively provide `NGROK_AUTHTOKEN` and `LLM_API_KEY` as environment variables from a secret manager. `.env.example` is a reference only, not automatically loaded. Use a strong randomly generated key at least 24 ASCII characters long. Never commit secrets; revoke any previously exposed tokens.

### Run on your PC (a separate terminal)

```bash
python client/demo_rag.py --base-url https://YOUR-NGROK-DOMAIN/v1 --model qwen3.5:9b
```

Enter the gateway API key when prompted. Try a custom question:

```bash
python client/demo_rag.py --base-url https://YOUR-NGROK-DOMAIN/v1 --model qwen3.5:9b --question "What does ngrok do?"
```

Or use LangChain directly (in a Python file):

```python
from getpass import getpass
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="qwen3.5:9b",
    base_url="https://YOUR-NGROK-DOMAIN/v1",
    api_key=getpass("Gateway API key: "),
    max_tokens=512, timeout=300, streaming=False, use_responses_api=False)
print(llm.invoke("Explain RAG in two sentences.").content)
```

Press Ctrl+C on the GPU host to close the tunnel and stop the Ollama process started by this script. Confirm the tunnel has closed in your ngrok dashboard if needed. A pre-existing Ollama server is not stopped. Run without `--tunnel` for a loopback-only gateway test.

### Why port 8000 rather than 11434?

`PC -> HTTPS ngrok -> 127.0.0.1:8000 (Bearer API key) -> 127.0.0.1:11434 (Ollama)`

Ollama has management endpoints for operations such as pulling and deleting models. Authentication uses the gateway's Bearer API key, not an ngrok paid authentication feature. Never expose raw Ollama without access controls. The gateway exposes only authenticated model listing and non-streaming chat completions for one selected model. It limits body size, output tokens and concurrent requests. This is a learning demo, not production infrastructure: add rate limiting, cost controls, monitoring, network hardening and stronger identity management for a real service. The ngrok agent may inspect requests by default; do not use confidential data, and review inspection/retention settings before remote use.

## Model selection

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

## Troubleshooting

- GPU unavailable: select a GPU runtime, check drivers with `nvidia-smi`, check Ollama logs. T4 availability is not guaranteed.
- Out of memory: reduce context, choose a smaller/quantized model. A successful HTTP request is not proof of GPU acceleration.
- Connection refused: confirm Ollama is running and see `ollama.log` if this script started it. On a remote host check the gateway process too.
- 401: use the gateway API key, not the ngrok authtoken.
- 400: match model tag exactly, use non-streaming chat, and keep max_tokens <= 2048.
- 429: the demo gateway handles one generation at a time; retry after it finishes.
- 502: verify Ollama status and model availability. Large models may require more time or memory.
- Tunnel URL changes: copy the current URL after each new tunnel if the domain is not reserved.
- Different capabilities: not every model can do vision, tool calling, structured outputs, or embeddings. See [Model selection](#model-selection).

## Files and checks

- `notebooks/01_colab_t4.ipynb`: self-contained interactive tutorial.
- `server/ollama_runtime.py`: reusable runtime and model helpers.
- `server/remote_server.py`: authenticated gateway and optional ngrok integration.
- `client/demo_rag.py`: lexical retrieval + LangChain generation.
- `examples/sample_document.txt`: sample public text.
- `tests/test_gateway.py`: mocked API tests (`python -m unittest discover -s tests -v`).

No live GPU or ngrok session is included. Record actual GPU offload and generation speed before making benchmark claims. The mini RAG example uses lexical retrieval, not vector retrieval. Models are downloaded separately and retain their own licenses.

## Documentation

- https://docs.ollama.com/api
- https://docs.ollama.com/api/openai-compatibility
- https://ollama.com/library
- https://pyngrok.readthedocs.io/en/stable/
- https://ngrok.com/docs/
- https://research.google.com/colaboratory/faq.html
