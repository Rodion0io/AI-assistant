"""LiteLLM Proxy integration for the Harness layer.

Every model call (chat, compaction, embeddings) goes through the gateway:
URLs of model providers are rejected by the configuration classes.
"""

from .admin import (
    BudgetStatus,
    GatewayAdminClient,
    GatewayAdminError,
    KeySpec,
    VirtualKey,
)
from .client import create_llm_client, create_metered_llm_client
from .config import (
    EmbeddingsConfig,
    GatewayAdminConfig,
    GatewayConfig,
    SpendLogsConfig,
    is_direct_provider_url,
)
from .embeddings import Embedder, EmbeddingsError, GatewayEmbeddingsClient
from .metered import (
    JsonLogFormatter,
    MeteredLLMClient,
    UsageLedger,
    configure_json_logging,
)
from .usage import (
    SpendLog,
    SpendLogPage,
    SpendLogQuery,
    SpendLogsClient,
    SpendLogsError,
    SpendReport,
    SpendTotals,
    fetch_all_logs,
    summarize_spend,
)

__all__ = [
    "BudgetStatus",
    "Embedder",
    "EmbeddingsConfig",
    "EmbeddingsError",
    "GatewayAdminClient",
    "GatewayAdminConfig",
    "GatewayAdminError",
    "GatewayConfig",
    "GatewayEmbeddingsClient",
    "JsonLogFormatter",
    "KeySpec",
    "MeteredLLMClient",
    "SpendLog",
    "SpendLogPage",
    "SpendLogQuery",
    "SpendLogsClient",
    "SpendLogsConfig",
    "SpendLogsError",
    "SpendReport",
    "SpendTotals",
    "UsageLedger",
    "VirtualKey",
    "configure_json_logging",
    "create_llm_client",
    "create_metered_llm_client",
    "fetch_all_logs",
    "is_direct_provider_url",
    "summarize_spend",
]
