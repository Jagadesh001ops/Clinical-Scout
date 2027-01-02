"""The companies that run the models, and how their APIs differ.

To add one, write its class here, add it to PROVIDERS, and score it with the Cloudflare check and the
Doctors check before the app may use it. The same model can answer differently on another provider.
"""

import os
from datetime import datetime, time, timedelta, timezone

AGENT_1_MODEL = "openai/gpt-oss-20b"
AGENT_2_MODEL = "openai/gpt-oss-120b"


def _seconds_to_midnight_utc() -> float:
    now = datetime.now(timezone.utc)
    return (datetime.combine(now.date() + timedelta(days=1), time(), timezone.utc) - now).total_seconds()


class Groq:
    name = "groq"
    label = "Groq"
    settings = ("GROQ_API_KEY",)

    def missing(self) -> list[str]:
        return [name for name in self.settings if not os.getenv(name, "").strip()]

    def key(self) -> str:
        return os.getenv(self.settings[0], "").strip()

    def model_id(self, model: str) -> str:
        """The provider's own name for a model. Saved with each verdict, so it also tells the provider."""
        return model

    def chat_address(self) -> str:
        return "https://api.groq.com/openai/v1/chat/completions"

    def list_address(self) -> str:
        return "https://api.groq.com/openai/v1/models"

    def limits(self, max_tokens: int) -> dict:
        return {"include_reasoning": False, "max_completion_tokens": max_tokens}

    def daily_limit_wait(self, code: str | None) -> float | None:
        """Seconds until the daily limit resets, if an error says that it was reached. Groq uses a header instead."""
        return None

    def share_of_day(self, tokens: dict[str, tuple[int, int]]) -> dict[str, float]:
        """An estimate of the daily limit used, from each model's counted input and output tokens."""
        return {model: (read + written) / 200_000 for model, (read, written) in tokens.items()}


class Cloudflare(Groq):
    name = "cloudflare"
    label = "Cloudflare"
    settings = ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID")
    # Neurons per million tokens read and written, from Cloudflare's pricing page in January 2027.
    neurons = {AGENT_1_MODEL: (18_182, 27_273), AGENT_2_MODEL: (31_818, 68_182)}

    def _account(self) -> str:
        return f"https://api.cloudflare.com/client/v4/accounts/{os.getenv('CLOUDFLARE_ACCOUNT_ID', '').strip()}/ai"

    def model_id(self, model: str) -> str:
        return f"@cf/{model}"

    def chat_address(self) -> str:
        return f"{self._account()}/v1/chat/completions"

    def list_address(self) -> str:
        return f"{self._account()}/models/search?search=gpt-oss"

    def limits(self, max_tokens: int) -> dict:
        return {"max_tokens": max_tokens}

    def daily_limit_wait(self, code: str | None) -> float | None:
        # Status 429 is also used for 3040, a short lack of capacity, which is worth waiting for.
        return _seconds_to_midnight_utc() if code == "3036" else None

    def share_of_day(self, tokens: dict[str, tuple[int, int]]) -> dict[str, float]:
        """All models share one limit of 10,000 neurons, so they all get the same number."""
        used = sum(
            (read * self.neurons[model][0] + written * self.neurons[model][1]) / 1_000_000
            for model, (read, written) in tokens.items() if model in self.neurons
        )
        return dict.fromkeys(tokens, used / 10_000)


GROQ = Groq()
CLOUDFLARE = Cloudflare()
PROVIDERS = (GROQ, CLOUDFLARE)  # In the order the app tries them.
