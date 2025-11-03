# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import os
from collections.abc import AsyncIterable
from typing import ClassVar, override, Any

from azure.keyvault.secrets.aio import SecretClient
from agent_framework import BaseAgent, AgentThread, ChatMessage, Role, AgentRunResponse, AgentRunResponseUpdate
from agent_framework.exceptions import AgentException

from data_models.app_context import AppContext
from data_models.chat_context import ChatContext
from healthcare_agents.client import HealthcareAgentServiceClient
from healthcare_agents.config import config

logger = logging.getLogger(__name__)


class HealthcareAgent(BaseAgent):
    """Healthcare Agent class for interacting with Healthcare Agent Service.
    
    This agent wraps a Healthcare Agent Service client and implements the Agent Framework protocol.
    """

    def __init__(self,
                 name: str = None,
                 chat_ctx: ChatContext = None,
                 app_ctx: AppContext = None,
                 ):
        super().__init__()
        self.name = name
        self._chat_ctx = chat_ctx
        self._data_access = app_ctx.data_access
        self._client: HealthcareAgentServiceClient = None

        if not name:
            raise ValueError("Agent name is required.")
        if not chat_ctx:
            raise ValueError("Chat context is required.")
        if not app_ctx:
            raise ValueError("Application context is required.")

        # Initialize the HealthcareAgentServiceClient
        logger.debug("Initializing HealthcareAgentServiceClient.")
        self._client: HealthcareAgentServiceClient = HealthcareAgentServiceClient(
            agent_name=name,
            chat_ctx=chat_ctx,
            url=config.directline_url,
            keyvault_client=SecretClient(
                vault_url=os.getenv("KEYVAULT_ENDPOINT"),
                credential=app_ctx.credential,
            ),
            directline_secret_key=config.keyvault_secret_key_name.format(name=name),
            max_retries=config.max_retries,
            retry_delay=config.retry_delay,
            timeout=config.timeout
        )
        # Restore conversation ID if it exists
        if name in self._chat_ctx.healthcare_agents:
            self._client.set_conversation_id(
                self._chat_ctx.healthcare_agents[name].get("conversation_id", None))
        logger.debug(f"HealthcareAgent initialized: {name}")

    @property
    def client(self):
        return self._client

    def get_new_thread(self) -> AgentThread:
        """Create a new agent thread for conversation management."""
        logger.debug("Creating new AgentThread for HealthcareAgent.")
        return AgentThread()

    @override
    async def run(self, user_input: str | ChatMessage, thread: AgentThread = None, **kwargs: Any) -> AgentRunResponse:
        """Execute the agent with the given input and return a response.
        
        Args:
            user_input: The user's message (string or ChatMessage)
            thread: Optional thread for conversation context (not used by this agent)
            **kwargs: Additional keyword arguments
            
        Returns:
            AgentRunResponse containing the agent's response
        """
        # Convert input to string if it's a ChatMessage
        if isinstance(user_input, ChatMessage):
            message = user_input.content
        else:
            message = user_input
            
        logger.debug("Running HealthcareAgent with message: %s", message)
        if not message:
            raise AgentException("Message is required to invoke the agent.")
        
        # Get attachments and process the message
        attachments = await self.get_attachments()
        response_dict = await self.client.process(message, attachments)
        response_text = response_dict.get("text", "")
        
        # Create response message
        response_message = ChatMessage(
            role=Role.ASSISTANT,
            content=response_text
        )
        
        # Return AgentRunResponse
        return AgentRunResponse(
            messages=[response_message],
            text=response_text
        )

    @override
    async def run_stream(self, user_input: str | ChatMessage, thread: AgentThread = None, **kwargs: Any) -> AsyncIterable[AgentRunResponseUpdate]:
        """Execute the agent with streaming response (not implemented for this agent)."""
        raise NotImplementedError("Streaming is not implemented for HealthcareAgent.")

    async def get_attachments(self) -> list[dict]:
        """Get the attachments from the conversation history."""
        attachments = []
        for data in self._chat_ctx.patient_data:
            if data['type'] in ['x-ray image']:
                filename = data['filename']
                blob_sas_url = await self._data_access.blob_sas_delegate.get_blob_sas_url(data['url'])
                attachments.append({
                    'name': filename,
                    'contentType': ("image/png" if filename.endswith('.png')
                                    else "image/jpeg" if filename.endswith('.jpg')
                                    else "application/octet-stream"),
                    'contentUrl': blob_sas_url,
                })
        return attachments
