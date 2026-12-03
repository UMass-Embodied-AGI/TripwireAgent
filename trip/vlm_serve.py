"""The tripwire's vision-language model, served over HTTP (tripwire.server_transport asks it; its address goes in
the ``VLM_SERVER`` variable of the evaluation's environment):

    python -m trip.vlm_serve --model Qwen/Qwen3.5-9B --port 21009
    export VLM_SERVER=http://127.0.0.1:21009

    GET  /healthz                      -> ok once the model is loaded
    POST /ask  {prompt, images: [base64 PNG, ...], max_new_tokens}  -> {text, latency_s, batch}

The pictures go before the prompt in one user turn, the model's thinking off (the chat template's
``enable_thinking`` false, and any <think> block it writes anyway dropped), greedy decoding. Requests that
arrive while one batch is generating are answered together in the next (``--batch`` at most, padded on the
left), so several evaluation workers asking at once cost little more than one.
"""
import argparse
import base64
import io
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


THINK_END = '</think>'


def unthought(text):
    """A reply without its thinking, should the template have let it think anyway."""
    if THINK_END in text:
        text = text.split(THINK_END, 1)[1]
    return text.strip()


class Model:
    def __init__(self, name, device='cuda', dtype='bfloat16', think=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.name, self.think = name, think
        self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = 'left'
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=getattr(torch, dtype), device_map=device)
        self.model.eval()
        self.device = device

    def answer(self, requests, max_new_tokens=128):
        """The replies to ``requests`` ([(prompt, [PIL images]), ...]) as one batch."""
        import torch
        from PIL import Image
        texts, images = [], []
        for prompt, pictures in requests:
            content = [{'type': 'image', 'image': Image.fromarray(p) if not isinstance(p, Image.Image) else p}
                       for p in pictures]
            content.append({'type': 'text', 'text': prompt})
            texts.append(self.processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                                            add_generation_prompt=True, enable_thinking=self.think))
            images.append([c['image'] for c in content if c['type'] == 'image'])
        inputs = self.processor(text=texts, images=[i for group in images for i in group] or None,
                                padding=True, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        out = out[:, inputs['input_ids'].shape[1]:]
        return [unthought(t) for t in self.processor.batch_decode(out, skip_special_tokens=True)]


class Server:
    """Requests queued by the handlers, answered in batches by one worker thread."""

    def __init__(self, model, batch=16, linger=.02):
        self.model, self.batch, self.linger = model, batch, linger
        self.queue, self.served, self.batches = queue.Queue(), 0, 0
        threading.Thread(target=self.loop, daemon=True).start()

    def ask(self, prompt, images, max_new_tokens):
        done = threading.Event()
        item = {'prompt': prompt, 'images': images, 'new': max_new_tokens, 'done': done}
        self.queue.put(item)
        done.wait()
        return item

    def loop(self):
        while True:
            items = [self.queue.get()]
            deadline = time.time() + self.linger
            while len(items) < self.batch:
                try:
                    items.append(self.queue.get(timeout=max(deadline - time.time(), 0.)))
                except queue.Empty:
                    break
            began = time.time()
            try:
                texts = self.model.answer([(i['prompt'], i['images']) for i in items], max(i['new'] for i in items))
                for item, text in zip(items, texts):
                    item['text'] = text
            except Exception as exc:                                        # noqa: BLE001
                for item in items:
                    item['error'] = f'{type(exc).__name__}: {exc}'[:400]
            took = time.time() - began
            self.served, self.batches = self.served + len(items), self.batches + 1
            for item in items:
                item.update(latency_s=round(took, 3), batch=len(items))
                item['done'].set()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', default='Qwen/Qwen3.5-9B')
    parser.add_argument('--think', action='store_true', help="let the model think before answering (off: the template's "
                                                              'enable_thinking false)')
    parser.add_argument('--port', type=int, default=21009)
    parser.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'],
                        help='float16 on a GPU without native bfloat16')
    parser.add_argument('--batch', type=int, default=16, help='requests answered together at most')
    parser.add_argument('--linger', type=float, default=.02, help='s a batch waits for more requests')
    args = parser.parse_args()
    from PIL import Image
    began = time.time()
    model = Model(args.model, dtype=args.dtype, think=args.think)
    print(f'VLM_SERVE {args.model} loaded in {time.time() - began:.0f} s, port {args.port}', flush=True)
    server = Server(model, args.batch, args.linger)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/healthz':
                self.reply(200, {'ok': True, 'model': args.model, 'served': server.served, 'batches': server.batches})
            else:
                self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/ask':
                return self.reply(404, {'error': 'not found'})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                images = [Image.open(io.BytesIO(base64.b64decode(b))).convert('RGB') for b in body.get('images', [])]
                item = server.ask(body['prompt'], images, int(body.get('max_new_tokens', 128)))
            except Exception as exc:                                        # noqa: BLE001
                return self.reply(400, {'error': f'{type(exc).__name__}: {exc}'[:400]})
            if 'error' in item:
                return self.reply(500, {'error': item['error']})
            self.reply(200, {'text': item['text'], 'latency_s': item['latency_s'], 'batch': item['batch']})

    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
