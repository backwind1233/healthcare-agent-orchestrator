# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from dataclasses import dataclass
from typing import Any, Callable, Coroutine

from agent_framework import ChatAgent
from agent_framework.azure import AzureOpenAIChatClient

from data_models.chat_context import ChatContext
from data_models.data_access import DataAccess
from data_models.app_context import AppContext


@dataclass(frozen=True)
class PluginConfiguration:
    """
    Configuration for a plugin (tool) in the Agent Framework environment. Attributes are read-only and set during initialization.

    Attributes:
    -----------
    chat_client : AzureOpenAIChatClient
        The Azure OpenAI chat client for creating agents and invoking AI services.
    agent : ChatAgent
        The chat agent instance that can execute tools and interact with AI services.
    chat_ctx : ChatContext
        A composite object that contains chat history and chat session data.
    agent_config : dict
        The configuration of the agent. Loaded from agents.yaml file.
    data_access : DataAccess
        A composite object that contains data access objects for read/write data to storage.
    """
    chat_client: AzureOpenAIChatClient
    agent: ChatAgent
    app_ctx: AppContext
    chat_ctx: ChatContext
    agent_config: dict
    data_access: DataAccess
    azureml_token_provider: Callable[[], Coroutine[Any, Any, str]]
