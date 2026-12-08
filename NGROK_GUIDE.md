# ngrok: from local port to public HTTPS

ngrok provides network connectivity, not a GPU or model hosting. Run the ngrok agent on the same authorized GPU host as Ollama and the API gateway. Do not operate this remote service on managed Colab in violation of its usage restrictions.

1. Create an account at https://dashboard.ngrok.com/signup and sign in.
2. Open https://dashboard.ngrok.com/get-started/your-authtoken and copy your personal authtoken. If account verification is required, complete it.
3. On the authorized host, install Ollama and the Python requirements. `pyngrok` downloads/manages the ngrok agent; no separate CLI install is required for this tutorial.
4. Run `python server/remote_server.py --model qwen3.5:9b --tunnel`. Enter the authtoken when asked; the script starts Ollama and creates the HTTPS tunnel.
5. Save the printed base URL and private API key separately. In your PC application, use the URL ending `/v1`, the exact model name, and the gateway key. The key is sent as `Authorization: Bearer ...` by ChatOpenAI.
6. Stop with Ctrl+C when finished. The tunnel should close when the process ends; confirm in the ngrok dashboard if needed.

| Item | Purpose | Secret? |
|---|---|---|
| ngrok account authtoken | Authorizes the agent to create a tunnel | Yes; GPU host only |
| Gateway API key | Authorizes inference requests | Yes; GPU host and trusted client |
| HTTPS URL | Address of the API | Not a substitute for authentication |
| Model name | Selects the loaded model | No |

The included code exposes port 8000 (restricted gateway), not port 11434 (raw Ollama). Never expose raw Ollama without access controls. The gateway uses application-level Bearer authentication, not ngrok Basic Auth; no separate paid authentication feature is assumed. Check account limits and data handling before deploying.
