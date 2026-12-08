"""Optional authenticated API gateway + ngrok on an authorized GPU host.
Do not use managed Colab to operate an unrelated remote API service.
"""
import argparse
import hmac
import os
import secrets
from getpass import getpass
from contextlib import asynccontextmanager
import asyncio
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
import uvicorn
from ollama_runtime import BASE_URL, start_ollama, load_chat, stop_process


def create_app(model, api_key, upstream=BASE_URL, transport=None):
    # Only one selected model, no Ollama management endpoints, no request logs.
    if not api_key or len(api_key) < 24 or not api_key.isascii():
        raise ValueError('API key must contain at least 24 ASCII characters.')
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=300, transport=transport) as client:
            app.state.client = client
            app.state.slot = asyncio.Semaphore(1)
            yield
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def authorize(authorization):
        if not authorization or not hmac.compare_digest(authorization.encode(), ('Bearer ' + api_key).encode()):
            raise HTTPException(401, 'Invalid API key', headers={'WWW-Authenticate': 'Bearer'})

    @app.get('/v1/models')
    async def models(authorization: str | None = Header(default=None)):
        authorize(authorization)
        return {'object': 'list', 'data': [{'id': model, 'object': 'model', 'owned_by': 'ollama'}]}

    @app.post('/v1/chat/completions')
    async def completions(request: Request, authorization: str | None = Header(default=None)):
        authorize(authorization)
        # A small demo gateway, not a production security boundary.
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 256_000:
                raise HTTPException(413, 'Request too large')
        import json
        try:
            data = json.loads(body)
        except (ValueError, UnicodeError):
            raise HTTPException(400, 'Invalid JSON')
        if not isinstance(data, dict) or data.get('model') != model:
            raise HTTPException(400, 'Use the configured model name')
        if data.get('stream'):
            raise HTTPException(400, 'This demo gateway supports non-streaming requests only')
        limit = data.get('max_tokens', 512)
        if type(limit) is not int or not 1 <= limit <= 2048:
            raise HTTPException(400, 'max_tokens must be between 1 and 2048')
        data['max_tokens'] = limit
        data['stream'] = False
        if app.state.slot.locked():
            raise HTTPException(429, 'Model is busy; retry later')
        async with app.state.slot:
            try:
                result = await app.state.client.post(upstream + '/v1/chat/completions', json=data)
            except httpx.RequestError:
                raise HTTPException(502, 'Ollama unavailable or timed out')
        return Response(result.content, status_code=result.status_code, media_type='application/json')
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen3.5:9b')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--tunnel', action='store_true', help='Open ngrok HTTPS tunnel')
    args = parser.parse_args()
    token = os.environ.get('NGROK_AUTHTOKEN')
    if args.tunnel and not token:
        token = getpass('ngrok dashboard authtoken: ')
        if not token:
            raise SystemExit('ngrok authtoken required')
    key = os.environ.get('LLM_API_KEY') or secrets.token_urlsafe(32)
    app = create_app(args.model, key)
    process = None
    tunnel = None
    try:
        process = start_ollama(args.context)
        load_chat(args.model, args.context)
        url = f'http://127.0.0.1:{args.port}'
        if args.tunnel:
            from pyngrok import ngrok, conf
            config = conf.PyngrokConfig(auth_token=token, config_version='3')
            # Expose only our bearer-auth gateway, never raw port 11434.
            tunnel = ngrok.connect(upstream={'url': url}, bindings=['public'], pyngrok_config=config)
            url = tunnel.public_url
            if not url.startswith('https://'):
                raise RuntimeError('Expected an HTTPS endpoint')
        print('\nBase URL:', url + '/v1', flush=True)
        print('Model:', args.model, flush=True)
        if 'LLM_API_KEY' not in os.environ:
            print('Private API key (copy securely; never publish):', key, flush=True)
        else:
            print('API key: configured through LLM_API_KEY', flush=True)
        uvicorn.run(app, host='127.0.0.1', port=args.port, access_log=False)
    finally:
        try:
            if tunnel is not None:
                from pyngrok import ngrok
                ngrok.disconnect(tunnel.public_url, pyngrok_config=config)
        finally:
            stop_process(process)


if __name__ == '__main__':
    main()
