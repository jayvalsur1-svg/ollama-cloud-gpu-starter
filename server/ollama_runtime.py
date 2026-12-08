"""Reusable local Ollama startup, model selection and diagnostics."""
import os
import shutil
import subprocess
import time
from pathlib import Path
import requests

BASE_URL = 'http://127.0.0.1:11434'


def api(path, payload=None, timeout=300):
    if payload is None:
        response = requests.get(BASE_URL + path, timeout=timeout)
    else:
        response = requests.post(BASE_URL + path, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def ready():
    try:
        api('/api/tags', timeout=2)
        return True
    except (requests.RequestException, ValueError):
        return False


def start_ollama(context=4096, keep_alive='10m'):
    """Returns our process, or None if an existing server is reused."""
    binary = shutil.which('ollama')
    if not binary:
        raise RuntimeError('Install Ollama first: https://ollama.com/download')
    if ready():
        print('Reusing Ollama; existing server configuration is unchanged.')
        return None
    env = dict(os.environ, OLLAMA_HOST='127.0.0.1:11434',
               OLLAMA_CONTEXT_LENGTH=str(context), OLLAMA_KEEP_ALIVE=keep_alive,
               OLLAMA_MAX_LOADED_MODELS='1', OLLAMA_NUM_PARALLEL='1')
    with Path('ollama.log').open('a') as log:
        process = subprocess.Popen([binary, 'serve'], env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            if process.poll() is not None:
                break
            if ready():
                print('Ollama ready at', BASE_URL)
                return process
            time.sleep(1)
        raise RuntimeError('Ollama did not start. Inspect ollama.log.')
    except BaseException:
        stop_process(process)
        raise


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def pull_model(model):
    subprocess.run(['ollama', 'pull', model], check=True)
    details = api('/api/show', {'model': model})
    print('Model capabilities:', details.get('capabilities', 'not reported'))
    return details


def load_chat(model, context=4096, keep_alive='10m'):
    details = pull_model(model)
    capabilities = details.get('capabilities', [])
    if capabilities and 'completion' not in capabilities:
        raise ValueError('Choose a chat/completion model. See embedding example separately.')
    api('/api/generate', {'model': model, 'prompt': '', 'stream': False,
                          'keep_alive': keep_alive, 'options': {'num_ctx': context}})
    print('Preload requested:', model)
    return details


def diagnostics():
    for model in api('/api/ps').get('models', []):
        total = model.get('size', 0)
        vram = model.get('size_vram', 0)
        print(f"{model['name']}: {vram / 2**30:.2f} GiB VRAM / {total / 2**30:.2f} GiB reported memory")
    if shutil.which('nvidia-smi'):
        subprocess.run(['nvidia-smi'], check=False)
    else:
        print('nvidia-smi not available; GPU acceleration not confirmed.')


def chat(model, prompt, context=4096, keep_alive='10m'):
    result = api('/api/chat', {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                               'stream': False, 'keep_alive': keep_alive,
                               'options': {'num_ctx': context, 'num_predict': 512}})
    print(result['message']['content'])
    if result.get('eval_duration'):
        print(f"Generation: {result.get('eval_count', 0) * 1e9 / result['eval_duration']:.2f} tokens/s")
    return result
