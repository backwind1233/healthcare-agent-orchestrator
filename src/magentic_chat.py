# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_ext.models.openai import AzureOpenAIChatCompletionClient
from agent_framework import ChatAgent

from data_models.app_context import AppContext
from group_chat import GroupChatOrchestrator


def convert_tools(agent: ChatAgent):
    """
    Convert Agent Framework agent tools to autogen format.
    Agent Framework stores tools differently than Semantic Kernel.
    """
    tools = []
    
    # Agent Framework agents may have tools registered
    # These are typically stored as callables
    if hasattr(agent, '_tools') and agent._tools:
        for tool in agent._tools:
            if callable(tool):
                tools.append(tool)
    
    return tools


def create_magentic_chat(orchestrator: GroupChatOrchestrator, app_context: AppContext, input_func) -> MagenticOneGroupChat:
    """
    Create a MagenticOneGroupChat from a GroupChatOrchestrator.
    Args:
        orchestrator: GroupChatOrchestrator with Agent Framework agents
        app_context: Application context
        input_func: Function to get user input
    Returns:
        MagenticOneGroupChat instance
    """
    agent_config = app_context.all_agent_configs
    az_model_client = AzureOpenAIChatCompletionClient(
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
        model=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
        api_version="2025-04-01-preview",
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        azure_ad_token_provider=app_context.cognitive_services_token_provider,
    )

    # Convert Agent Framework agents to autogen AssistantAgents
    assistants = []
    for agent_name, agent in orchestrator.agents.items():
        # Get agent configuration
        agent_cfg = next((config for config in agent_config if agent.name == config["name"]), None)
        description = agent_cfg["description"] if agent_cfg else agent.name
        instructions = agent_cfg.get("instructions", "") if agent_cfg else ""
        
        # Create autogen AssistantAgent
        assistant = AssistantAgent(
            agent.name,
            model_client=az_model_client,
            tools=convert_tools(agent),
            system_message=instructions,
            description=description
        )
        assistants.append(assistant)

    # Add user proxy agent
    user_proxy = UserProxyAgent(
        name="user",
        description="The user. As a last resort, when all else has been tried, we can ask the user for information.",
        input_func=input_func
    )
    assistants.append(user_proxy)

    # Create MagenticOneGroupChat team
    team = MagenticOneGroupChat(assistants, model_client=az_model_client, max_turns=50)
    return team
