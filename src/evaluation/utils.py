# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import List
from agent_framework import ChatMessage, Role


def chat_history_to_readable_text(history: List[ChatMessage]) -> str:
    """
    Convert a list of ChatMessage objects to a human-readable text format.

    Args:
        history: List of ChatMessage objects containing the conversation

    Returns:
        A formatted string representation of the conversation
    """
    messages = ""
    for message in history:
        if not message.content:
            continue
        role = message.role.value.upper() if hasattr(message.role, 'value') else str(message.role).upper()
        if role == Role.ASSISTANT.value.upper():
            # Agent Framework ChatMessage may have metadata with agent name
            agent_name = getattr(message, 'name', None) or getattr(message, 'agent_name', 'unknown')
            role += f" (agent id: {agent_name})"
        messages += f"{role}:\n{message.content}\n\n---\n\n"

    return messages
