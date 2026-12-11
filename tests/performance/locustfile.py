"""Locust load test suite for AxiomDev OpenAI-compatible inference endpoints.

Usage:
  AXIOMDEV_API_KEY=axm_live_... AXIOMDEV_MODEL=axiom/llama3.2 \
      locust -f tests/performance/locustfile.py --host=http://127.0.0.1:8000
"""

from __future__ import annotations

import os

from locust import HttpUser, between, task


class AxiomDevDeveloperUser(HttpUser):
    """Simulates concurrent developer and SDK workloads."""

    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        api_key = os.environ.get("AXIOMDEV_API_KEY", "")
        self.model = os.environ.get("AXIOMDEV_MODEL", "axiom/llama3.2")
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    @task(1)
    def list_models(self) -> None:
        self.client.get("/v1/models", headers=self.headers, name="/v1/models")

    @task(3)
    def chat_completion_non_streaming(self) -> None:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Explain async Python in one sentence."}],
            "max_tokens": 64,
            "temperature": 0.2,
            "stream": False,
        }
        self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="/v1/chat/completions [non-stream]",
        )

    @task(2)
    def chat_completion_streaming(self) -> None:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Count from 1 to 5."}],
            "max_tokens": 32,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            stream=True,
            catch_response=True,
            name="/v1/chat/completions [stream]",
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            saw_done = False
            for line in resp.iter_lines(decode_unicode=True):
                if line and line.strip() == "data: [DONE]":
                    saw_done = True
            if not saw_done:
                resp.failure("Missing [DONE] SSE terminator")
