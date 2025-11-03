# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import importlib
import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Tuple, override

from pydantic import BaseModel
from agent_framework import ChatAgent, ChatMessage, AgentThread, Role
from agent_framework.azure import AzureOpenAIChatClient

from data_models.app_context import AppContext
from data_models.chat_context import ChatContext
from data_models.plugin_configuration import PluginConfiguration
from healthcare_agents import HealthcareAgent
from healthcare_agents import config as healthcare_agent_config
from utils.logging_http_client import create_logging_http_client
from utils.model_utils import model_supports_temperature

DEFAULT_MODEL_TEMP = 0
DEFAULT_TOOL_TYPE = "function"

logger = logging.getLogger(__name__)


class ChatRule(BaseModel):
    verdict: str
    reasoning: str


class GroupChatOrchestrator:
    """
    Orchestrates a group chat with multiple agents using Agent Framework.
    Implements custom selection and termination strategies via LLM calls.
    """
    
    def __init__(
        self,
        agents: List[ChatAgent],
        chat_client: AzureOpenAIChatClient,
        thread: AgentThread,
        facilitator_name: str,
        all_agent_configs: List[dict],
        max_iterations: int = 30
    ):
        self.agents = {agent.name: agent for agent in agents}
        self.chat_client = chat_client
        self.thread = thread
        self.facilitator_name = facilitator_name
        self.all_agent_configs = all_agent_configs
        self.max_iterations = max_iterations
        self.iteration_count = 0
        
    async def run(self, initial_message: str) -> List[ChatMessage]:
        """
        Run the group chat orchestration with initial user message.
        Returns the full conversation history.
        """
        # Add initial user message to thread
        await self.thread.add_message(ChatMessage(role=Role.USER, content=initial_message))
        self.iteration_count = 0
        
        # Start with facilitator
        current_agent_name = self.facilitator_name
        
        while self.iteration_count < self.max_iterations:
            self.iteration_count += 1
            logger.info(f"Iteration {self.iteration_count}: Agent '{current_agent_name}' speaking")
            
            # Get current agent
            current_agent = self.agents.get(current_agent_name)
            if not current_agent:
                logger.error(f"Agent '{current_agent_name}' not found, defaulting to facilitator")
                current_agent = self.agents[self.facilitator_name]
                current_agent_name = self.facilitator_name
            
            # Let agent respond
            try:
                response = await current_agent.run("Continue the conversation", thread=self.thread)
                logger.info(f"Agent '{current_agent_name}' response: {response.text[:100]}...")
            except Exception as e:
                logger.error(f"Error running agent '{current_agent_name}': {e}")
                break
            
            # Check if conversation should terminate
            should_terminate = await self._should_terminate()
            if should_terminate:
                logger.info("Termination condition met, ending conversation")
                break
            
            # Select next agent
            current_agent_name = await self._select_next_agent()
            logger.info(f"Selected next agent: {current_agent_name}")
        
        # Return full conversation history
        return await self.thread.get_messages()
    
    async def _should_terminate(self) -> bool:
        """Determine if conversation should end based on last message."""
        messages = await self.thread.get_messages()
        if not messages:
            return False
        
        last_message = messages[-1]
        
        termination_prompt = f"""
        Determine if the conversation should end based on the most recent message.
        You only have access to the last message in the conversation.

        Reply by giving your full reasoning, and the verdict. The verdict should be either "yes" or "no".

        You are part of a group chat with several AI agents and a user. 
        The agents names are: 
            {",".join([f"{agent['name']}" for agent in self.all_agent_configs])}

        If the most recent message is a question addressed to the user, return "yes".
        If the question is addressed to "we" or "us", return "yes". For example, if the question is "Should we proceed?", return "yes".
        If the question is addressed to another agent, return "no".
        If it is a statement addressed to another agent, return "no".
        Commands addressed to a specific agent should result in 'no' if there is clear identification of the agent.
        Commands addressed to "you" or "User" should result in 'yes'.
        If you are not certain, return "yes".

        EXAMPLES:
            - "User, can you confirm the correct patient ID?" => "yes"
            - "*ReportCreation*: Please compile the patient timeline. Let's proceed with *ReportCreation*." => "no"
            - "*ReportCreation*, please proceed ..." => "no"
            - "If you have any further questions or need assistance, feel free to ask." => "yes"
            - "Let's proceed with Radiology." => "no"
            - "*PatientStatus*, please use ..." => "no"
        
        Last message:
        {last_message.content}
        """
        
        # Create temporary agent for termination decision
        termination_agent = self.chat_client.create_agent(
            instructions=termination_prompt,
            response_format=ChatRule
        )
        temp_thread = termination_agent.get_new_thread()
        
        try:
            result = await termination_agent.run("Should we terminate?", thread=temp_thread)
            rule = ChatRule.model_validate_json(result.text)
            logger.info(f"Termination decision: {rule.verdict} (reasoning: {rule.reasoning})")
            return rule.verdict.lower() == "yes"
        except Exception as e:
            logger.error(f"Error in termination check: {e}")
            return True  # Default to terminating on error
    
    async def _select_next_agent(self) -> str:
        """Select which agent should speak next based on conversation history."""
        messages = await self.thread.get_messages()
        history_text = "\n".join([f"{msg.role}: {msg.content}" for msg in messages[-10:]])  # Last 10 messages
        
        selection_prompt = f"""
        You are overseeing a group chat between several AI agents and a human user.
        Determine which participant takes the next turn in a conversation based on the most recent participant. Follow these guidelines:

        1. **Participants**: Choose only from these participants:
            {chr(10).join([f"\t- {agent['name']}" for agent in self.all_agent_configs])}

        2. **General Rules**:
            - **{self.facilitator_name} Always Starts**: {self.facilitator_name} always goes first to formulate a plan. If the only message is from the user, {self.facilitator_name} goes next.
            - **Interactions between agents**: Agents may talk among themselves. If an agent requires information from another agent, that agent should go next.
                EXAMPLE:
                    "*agent_name*, please provide ..." then agent_name goes next.
            - **"back to you *agent_name***: If an agent says "back to you", that agent goes next.
                EXAMPLE:
                    "back to you *agent_name*" then output agent_name goes next.
            - **Once per turn**: Each participant can only speak once per turn.
            - **Default to {self.facilitator_name}**: Always default to {self.facilitator_name}. If no other participant is specified, {self.facilitator_name} goes next.
            - **Use best judgment**: If the rules are unclear, use your best judgment to determine who should go next, for the natural flow of the conversation.
            
        **Output**: Give the full reasoning for your choice and the verdict. The reasoning should include careful evaluation of each rule with an explanation. The verdict should be the name of the participant who should go next.

        History:
        {history_text}
        """
        
        # Create temporary agent for selection decision
        selection_agent = self.chat_client.create_agent(
            instructions=selection_prompt,
            response_format=ChatRule
        )
        temp_thread = selection_agent.get_new_thread()
        
        try:
            result = await selection_agent.run("Who should speak next?", thread=temp_thread)
            rule = ChatRule.model_validate_json(result.text)
            logger.info(f"Selection decision: {rule.verdict} (reasoning: {rule.reasoning})")
            
            # Validate agent name
            if rule.verdict in self.agents:
                return rule.verdict
            else:
                logger.warning(f"Selected agent '{rule.verdict}' not found, defaulting to facilitator")
                return self.facilitator_name
        except Exception as e:
            logger.error(f"Error in agent selection: {e}")
            return self.facilitator_name  # Default to facilitator on error


def create_auth_callback(chat_ctx: ChatContext) -> Callable[..., Awaitable[Any]]:
    """
    Creates an authentication callback for the plugin configuration.

    :param chat_ctx: The chat context to be used in the authentication.
    :return: A callable that returns an authentication token.
    """
    # TODO - get key or secret from Azure Key Vault for OpenAPI services.
    # Send the conversation ID as a header to the OpenAPI service.
    async def auth_callback():
        return {'conversation-id': chat_ctx.conversation_id}
    return auth_callback


def create_group_chat(
    app_ctx: AppContext, chat_ctx: ChatContext, participants: list[dict] = None
) -> Tuple[GroupChatOrchestrator, ChatContext]:
    participant_configs = participants or app_ctx.all_agent_configs
    participant_names = [cfg.get("name") for cfg in participant_configs]
    logger.info(f"Creating group chat with participants: {participant_names}")

    # Remove magentic agent from the list of agents. In the future, we could add agent type to deal with agents that should not be included in group chat.
    all_agents_config = [
        agent for agent in participant_configs if agent.get("name") != "magentic"
    ]

    def _create_chat_client() -> AzureOpenAIChatClient:
        """Create Azure OpenAI chat client for Agent Framework."""
        return AzureOpenAIChatClient(
            deployment_name=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
            api_version="2025-04-01-preview",
            async_credential=app_ctx.cognitive_services_token_provider
        )

    def _create_agent(agent_config: dict):
        """Create an agent with Agent Framework."""
        chat_client = _create_chat_client()
        
        # Check if this is a healthcare agent
        is_healthcare_agent = healthcare_agent_config.yaml_key in agent_config and bool(
            agent_config[healthcare_agent_config.yaml_key])
        
        if is_healthcare_agent:
            # Healthcare agents have custom implementation
            return HealthcareAgent(
                name=agent_config["name"],
                chat_ctx=chat_ctx,
                app_ctx=app_ctx
            )
        
        # Collect tools for this agent
        tools = []
        for tool in agent_config.get("tools", []):
            tool_name = tool.get("name")
            tool_type = tool.get("type", DEFAULT_TOOL_TYPE)

            # Add function tools
            if tool_type == "function":
                scenario = os.environ.get("SCENARIO")
                tool_module = importlib.import_module(f"scenarios.{scenario}.tools.{tool_name}")
                
                # Create plugin configuration for the tool
                # Note: We create a temporary agent first to get plugin config
                temp_agent = chat_client.create_agent(instructions="Temporary")
                plugin_config = PluginConfiguration(
                    chat_client=chat_client,
                    agent=temp_agent,
                    agent_config=agent_config,
                    data_access=app_ctx.data_access,
                    chat_ctx=chat_ctx,
                    azureml_token_provider=app_ctx.azureml_token_provider,
                    app_ctx=app_ctx,
                )
                
                # Get plugin instance and extract its methods as tools
                plugin = tool_module.create_plugin(plugin_config)
                # Get all callable methods from the plugin (excluding private methods)
                for attr_name in dir(plugin):
                    if not attr_name.startswith('_'):
                        attr = getattr(plugin, attr_name)
                        if callable(attr):
                            tools.append(attr)
                            
            elif tool_type == "openapi":
                # OpenAPI tools are not directly supported in Agent Framework in the same way
                # This would require custom implementation or use of OpenAPI client
                logger.warning(f"OpenAPI tool type not yet migrated for agent {agent_config['name']}, tool {tool_name}")
                # TODO: Implement OpenAPI tool support
            else:
                raise ValueError(f"Unknown tool type: {tool_type}")

        # Configure temperature if model supports it
        if model_supports_temperature():
            temperature = agent_config.get("temperature", DEFAULT_MODEL_TEMP)
            logger.info(f"Setting model temperature for agent {agent_config['name']} to {temperature}")
        else:
            temperature = None
            logger.info(f"Model does not support temperature. Setting temperature to None for agent {agent_config['name']}")
        
        # Prepare instructions
        instructions = agent_config.get("instructions", "")
        if agent_config.get("facilitator") and instructions:
            instructions = instructions.replace(
                "{{aiAgents}}", "\n\t\t".join([f"- {agent['name']}: {agent['description']}" for agent in all_agents_config]))

        # Create agent with Agent Framework
        agent = chat_client.create_agent(
            name=agent_config["name"],
            instructions=instructions,
            tools=tools if tools else None,
            temperature=temperature,
            seed=42
        )
        
        return agent

    # Find facilitator
    facilitator_agent = next((agent for agent in all_agents_config if agent.get("facilitator")), all_agents_config[0])
    facilitator = facilitator_agent["name"]
    
    # Create all agents
    agents = [_create_agent(agent) for agent in all_agents_config]
    
    # Create or get thread from chat context
    if chat_ctx.thread is None:
        # Create new thread using first agent
        chat_ctx.thread = agents[0].get_new_thread()
    
    # Create orchestrator chat client
    orchestrator_chat_client = _create_chat_client()
    
    # Create and return group chat orchestrator
    orchestrator = GroupChatOrchestrator(
        agents=agents,
        chat_client=orchestrator_chat_client,
        thread=chat_ctx.thread,
        facilitator_name=facilitator,
        all_agent_configs=all_agents_config,
        max_iterations=30
    )

    return (orchestrator, chat_ctx)
