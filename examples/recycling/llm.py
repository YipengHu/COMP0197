# talks to a small language model that runs on this laptop, through Ollama (https://ollama.com)
# nothing is sent to the internet. Setting it up is described in docs/setup.md

import base64
import io
import json
import time
import urllib.error
import urllib.request

from PIL import ImageOps

from data import open_image


URL = 'http://localhost:11434/api/chat'
MODEL = 'qwen3-vl:2b-instruct'  # 2 billion weights, takes text and photos, 1.9 GB to download


def ask(prompt, photo=None, answer_format=None, model=MODEL, max_tokens=150):
    # returns the answer as text, and the seconds it took
    message = {'role': 'user', 'content': prompt}
    if photo:
        file = io.BytesIO()
        ImageOps.contain(open_image(photo), (512, 512)).save(file, 'JPEG')
        message['images'] = [base64.b64encode(file.getvalue()).decode()]
    body = {'model': model, 'messages': [message], 'stream': False,
            'options': {'temperature': 0, 'num_predict': max_tokens}}  # 0: always take the most probable token
    if answer_format:
        body['format'] = answer_format
    request = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    # go straight to this laptop, even if a proxy is set for the internet
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.time()
    try:
        with opener.open(request, timeout=600) as reply:
            text = json.load(reply)['message']['content']
    except urllib.error.HTTPError as error:
        raise SystemExit(f'Ollama said: {error.read().decode()}\nIf the model is missing, run:  ollama pull {model}')
    except urllib.error.URLError:
        raise SystemExit('Cannot reach Ollama. Start it with:  ollama serve  (see docs/setup.md)')
    return text.strip(), time.time() - start
