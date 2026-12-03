"""The agent's model: OpenAI's Responses API over urllib, what a reply costs, and the ledger a run's spend is kept in.

The key is read from ``OPENAI_API_KEY``, else from the file ``OPENAI_API_KEY_FILE`` names; ``OPENAI_BASE_URL``
(default https://api.openai.com/v1) points at another endpoint that speaks the same API.
"""
import json
import os
from pathlib import Path
import time

BASE_URL = 'https://api.openai.com/v1'


class ApiError(RuntimeError):
    """An HTTP error from the API: ``status``, and how long it asked us to wait (s), if it did."""

    def __init__(self, status, message, retry_after=None):
        super().__init__(f'HTTP {status}: {message}')
        self.status, self.retry_after = status, retry_after

    @property
    def retryable(self):
        """Rate limits, timeouts and server errors pass; a refused request does not -- nor a 429 for a quota
        that is gone, which waiting does not bring back."""
        if 'insufficient_quota' in str(self) or 'exceeded your current quota' in str(self):
            return False
        return self.status in (408, 409, 429) or self.status >= 500


def api_key():
    key = os.environ.get('OPENAI_API_KEY')
    if not key and os.environ.get('OPENAI_API_KEY_FILE'):
        key = Path(os.environ['OPENAI_API_KEY_FILE']).read_text()
    if not key or not key.strip():
        raise RuntimeError('no API key: set OPENAI_API_KEY, or OPENAI_API_KEY_FILE to a file that holds it')
    return key.strip()


def openai_request(path, body=None, timeout=120, headers=None):
    """One call to the API. ``headers``: a dict that gets the reply's headers. An HTTP error comes back as
    ApiError, network trouble as the OSError urllib raises."""
    import urllib.error
    import urllib.request
    base = (os.environ.get('OPENAI_BASE_URL') or BASE_URL).rstrip('/')
    request = urllib.request.Request(
        f'{base}/{path}', data=None if body is None else json.dumps(body).encode(),
        headers={'Authorization': f'Bearer {api_key()}', 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            if headers is not None:
                headers.update({k.lower(): v for k, v in reply.headers.items()})
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors='replace')
        try:
            detail = json.loads(detail)['error']['message']
        except Exception:                                                   # noqa: BLE001
            pass
        wait = None
        try:
            if exc.headers.get('retry-after-ms'):
                wait = float(exc.headers['retry-after-ms']) / 1000
            elif exc.headers.get('retry-after'):
                wait = float(exc.headers['retry-after'])
        except (TypeError, ValueError):
            pass
        raise ApiError(exc.code, detail[:400], wait) from None


# $ per 1M tokens: uncached input, cached input, output (reasoning is billed as output; images are in the
# input), cache writes. A model not listed here cannot be run against a budget: add its prices first.
PRICES = {'gpt-6.1-sol': (2.00, .10, 10.00, 2.50)}


def cost_usd(model, usage):
    """What a reply's ``usage`` costs ($) at PRICES, or None for a model not priced there."""
    price = PRICES.get(model)
    if price is None or not usage:
        return None
    total, out = usage.get('input_tokens') or 0, usage.get('output_tokens') or 0
    details = usage.get('input_tokens_details') or {}
    cached, writes = details.get('cached_tokens') or 0, details.get('cache_write_tokens') or 0
    return ((total - cached - writes) * price[0] + cached * price[1] + out * price[2]
            + writes * price[3]) / 1e6


class BudgetSpent(RuntimeError):
    """A run's ledger has reached its budget: no more calls."""


class Ledger:
    """Every paid call of a run, a JSON line each in one file the run's workers all append to -- time, model,
    tokens, cost ($) and the run's total so far. With ``budget`` ($), ``check`` refuses a call once the file's
    total has reached it."""

    def __init__(self, path, budget=None):
        self.path, self.budget = Path(path), budget

    def spent(self):
        if not self.path.exists():
            return 0.
        spent = 0.
        for line in self.path.read_text().splitlines():
            try:
                spent += json.loads(line).get('cost_usd') or 0.
            except ValueError:          # empty, or another worker's line not all written yet
                pass
        return spent

    def check(self):
        if self.budget is not None:
            spent = self.spent()
            if spent >= self.budget:
                raise BudgetSpent(f'${spent:.4f} spent of a ${self.budget:.2f} budget ({self.path})')

    def add(self, model, usage, cost, where=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        details = usage.get('output_tokens_details') or {}
        line = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'model': model,
                'input_tokens': usage.get('input_tokens'),
                'cached_tokens': (usage.get('input_tokens_details') or {}).get('cached_tokens'),
                'cache_write_tokens': (usage.get('input_tokens_details') or {}).get('cache_write_tokens'),
                'output_tokens': usage.get('output_tokens'),
                'reasoning_tokens': details.get('reasoning_tokens'),
                'cost_usd': None if cost is None else round(cost, 6), **(where or {})}
        line['total_usd'] = round(self.spent() + (cost or 0.), 6)
        with open(self.path, 'a') as f:
            f.write(json.dumps(line) + '\n')
