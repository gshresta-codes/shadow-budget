import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = Path(os.getenv("SB_DB_PATH", ROOT / "data" / "shadow_budget.duckdb"))
SAMPLE_CSV = ROOT / "sample_data" / "contracts_sample.csv.gz"


class ConfigError(ValueError):
    """A provider setting is invalid or missing (raised when a client is created)."""


# Model providers. "anthropic" is the default; "openai_compat" is any hosted
# OpenAI-compatible chat-completions API (e.g. the Groq free tier).
PROVIDERS = ("anthropic", "openai_compat")
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openai_compat": "openai/gpt-oss-120b"}

# Agent settings. Provider, model and effort are env vars so the deploy can
# change them without a code change.
AGENT_PROVIDER = os.getenv("SB_PROVIDER", "anthropic")
AGENT_MODEL = os.getenv("SB_MODEL", DEFAULT_MODELS.get(AGENT_PROVIDER, DEFAULT_MODELS["anthropic"]))
AGENT_EFFORT = os.getenv("SB_EFFORT", "medium")

# OpenAI-compatible provider settings (used by the agent and the judge).
OPENAI_BASE_URL = os.getenv("SB_OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_API_KEY = os.getenv("SB_OPENAI_API_KEY", "")
OPENAI_MAX_TOKENS = int(os.getenv("SB_OPENAI_MAX_TOKENS", "4096"))
OPENAI_REASONING_EFFORT = os.getenv("SB_OPENAI_REASONING_EFFORT") or None

# Eval judge. Defaults to the agent's provider; an openai_compat judge uses the
# agent model when the agent is also openai_compat.
JUDGE_PROVIDER = os.getenv("SB_JUDGE_PROVIDER", AGENT_PROVIDER)
JUDGE_MODEL = os.getenv(
    "SB_JUDGE_MODEL",
    DEFAULT_MODELS["anthropic"] if JUDGE_PROVIDER != "openai_compat"
    else AGENT_MODEL if AGENT_PROVIDER == "openai_compat" else DEFAULT_MODELS["openai_compat"],
)

MAX_AGENT_STEPS = int(os.getenv("SB_MAX_STEPS", "8"))

# Public-demo guard rails (the deploy pays for every question)
RATE_LIMIT_PER_IP_PER_HOUR = int(os.getenv("SB_RATE_LIMIT_PER_HOUR", "20"))
DAILY_QUESTION_CAP = int(os.getenv("SB_DAILY_CAP", "300"))


def check_provider(provider: str) -> str:
    if provider not in PROVIDERS:
        raise ConfigError(f"Unknown provider {provider!r}; valid values are: {', '.join(PROVIDERS)}")
    return provider
