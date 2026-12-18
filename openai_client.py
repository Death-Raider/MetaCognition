"""Small OpenAI chat client with retries, shared by the judge and the dataset creation."""
import os
import time

import httpx

URL = "https://api.openai.com/v1/chat/completions"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAIClient:
    def __init__(self, model="gpt-4.1", temperature=0.2, max_retries=5):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            timeout=120.0,
        )

    def chat(self, messages) -> str:
        """Return the reply as a JSON-object string. Raises if it still fails after the retries."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        for attempt in range(self.max_retries + 1):
            error = None
            try:
                response = self.client.post(URL, json=payload)
                if response.status_code not in RETRY_STATUS:
                    response.raise_for_status()
                    return response.json()["choices"][0]["message"]["content"]
                error = f"HTTP {response.status_code}: {response.text[:200]}"
            except httpx.TransportError as e:
                error = repr(e)
            if attempt < self.max_retries:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenAI request failed after {self.max_retries + 1} attempts: {error}")
