# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import os
import re
import textwrap
from uuid import uuid4
from typing import Annotated

from azure.core.exceptions import ResourceNotFoundError
from agent_framework import ChatMessage, Role
from agent_framework.azure import AzureOpenAIChatClient

from data_models.chat_artifact import ChatArtifact, ChatArtifactFilename, ChatArtifactIdentifier
from data_models.chat_context import ChatContext
from data_models.data_access import DataAccess
from data_models.patient_data import PatientDataAnswer, PatientTimeline
from data_models.plugin_configuration import PluginConfiguration
from routes.views.patient_data_answer_routes import get_patient_data_answer_source_url
from routes.views.patient_timeline_routes import get_patient_timeline_entry_source_url

logger = logging.getLogger(__name__)


def create_plugin(plugin_config: PluginConfiguration):
    return PatientDataPlugin(
        plugin_config.chat_client,
        plugin_config.chat_ctx,
        plugin_config.data_access
    )


def _is_valid(input: str) -> bool:
    pattern = "\\w+[\\s\\w\\-\\.]*"
    return bool(re.match(pattern, input))


class PatientDataPlugin:
    def __init__(self, chat_client: AzureOpenAIChatClient, chat_ctx: ChatContext, data_access: DataAccess):
        self.chat_ctx = chat_ctx
        self.root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.chat_client = chat_client
        self.data_access = data_access

    async def load_patient_data(self, patient_id: Annotated[str, "The patient ID to load data for"]) -> str:
        """Load patient images and reports from data store. The output will contain a list of files with name and type."""
        if not _is_valid(patient_id):
            return "Invalid patient ID"

        try:
            self.chat_ctx.patient_id = patient_id

            # Load patient metadata
            clinical_note_metadatas = await self.data_access.clinical_note_accessor.get_metadata_list(patient_id)
            image_metadatas = await self.data_access.image_accessor.get_metadata_list(patient_id)
            self.chat_ctx.patient_data = clinical_note_metadatas + image_metadatas

            response = json.dumps({
                "clinical notes": clinical_note_metadatas,
                "images": image_metadatas
            })
            logger.info(f"Loaded patient data for {patient_id}: {response}")
            return response
        except Exception:
            # try to retrieve valid patients:
            patients = await self.data_access.clinical_note_accessor.get_patients()
            logger.exception(f"Error loading patient data for {patient_id}")
            return f"Invalid patient ID: {patient_id}. Choose from following patient IDs: {", ".join(patients)}"

    async def create_timeline(self, patient_id: Annotated[str, "The patient ID to be used"]) -> str:
        """Creates a clinical timeline for a patient."""
        conversation_id = self.chat_ctx.conversation_id
        files = await self.data_access.clinical_note_accessor.read_all(patient_id)

        # Create chat messages for the timeline generation
        messages = [
            ChatMessage(
                role=Role.SYSTEM,
                content=textwrap.dedent("""
                    Create a Patient Timeline: Organize the patient data in chronological order to create a
                    clear timeline of the patient's medical history and treatment. Use the provided clinical
                    notes. The timeline will be used as background for a molecular tumor board discussion.
                    Be sure to include all relevant details such as:
                    - Initial presentation and diagnosis
                    - All biomarkers
                    - Dates, doseages, and cycles of treatments
                    - Surgeries
                    - Biopsies or other pathology results
                    - Response to treatment, including dates and details of imaging used to evaluate response
                    - Any other relevant details
                    Be sure to include an overview of patient demographics and a summary of current status.
                    Add the referenced clinical note as a source. A source may contain multiple sentences.
                """).strip()
            ),
            ChatMessage(
                role=Role.SYSTEM,
                content="You have access to the following patient history:\n" + json.dumps(files)
            )
        ]

        # Create a temporary agent for structured output generation
        # Use response_format for structured output (JSON schema)
        agent = self.chat_client.create_agent()
        thread = agent.get_new_thread()
        
        # Add messages to thread
        for msg in messages:
            await thread.add_message(msg)
        
        # Generate timeline with structured output
        response_format = self._get_response_format(PatientTimeline)
        chat_resp = await agent.run(
            messages[-1].content,
            thread=thread,
            response_format=response_format
        )

        # Parse the response to PatientTimeline object
        timeline = PatientTimeline.model_validate_json(chat_resp.text)
        timeline.patient_id = patient_id

        # Save patient timeline
        artifact_id = ChatArtifactIdentifier(
            conversation_id=self.chat_ctx.conversation_id,
            patient_id=patient_id,
            filename=ChatArtifactFilename.PATIENT_TIMELINE
        )
        artifact = ChatArtifact(artifact_id, data=chat_resp.text.encode('utf-8'))
        await self.data_access.chat_artifact_accessor.write(artifact)

        # Format the timeline for display
        response = ""
        indent = " " * 4
        for entry_index, entry in enumerate(timeline.entries):
            response += f"- {entry.date}: {entry.title}\n"
            response += f"{indent}- {entry.description}\n"
            for src_idx, src in enumerate(entry.sources):
                note_url = get_patient_timeline_entry_source_url(conversation_id, patient_id, entry_index, src_idx)
                source_text = " ".join(src.sentences) if src.sentences else "No text provided"
                shortened_source_text = textwrap.shorten(source_text, width=160, placeholder="\u2026")
                response += f"{indent}- Source: [{shortened_source_text}]({note_url})\n"
        logger.info(f"Created timeline for {patient_id}: {response}")

        return response

    async def process_prompt(
        self, 
        patient_id: Annotated[str, "The patient ID to be used"],
        prompt: Annotated[str, "The prompt to be processed as the system prompt"]
    ) -> str:
        """Processes the given prompt using the large text corpus and generates a response. The prompt is passed to a LLM as a system prompt."""
        if not _is_valid(patient_id):
            return "Invalid patient ID"

        conversation_id = self.chat_ctx.conversation_id
        files = await self.data_access.clinical_note_accessor.read_all(patient_id)

        # Create chat messages
        messages = [
            ChatMessage(
                role=Role.SYSTEM,
                content="When answering questions, always base the answer strictly on the patient's history. You may infer the " +
                        "answer if it is not directly available. Provide your reasoning if you have inferred the answer. Use the " +
                        "provided clinical notes. Add the referenced clinical notes as sources. A source may contain " +
                        "multiple sentences."
            ),
            ChatMessage(
                role=Role.SYSTEM,
                content="You have access to the following patient history:\n" + json.dumps(files)
            ),
            ChatMessage(
                role=Role.SYSTEM,
                content=prompt
            )
        ]

        # Create agent and generate response with structured output
        agent = self.chat_client.create_agent()
        thread = agent.get_new_thread()
        
        for msg in messages:
            await thread.add_message(msg)
        
        response_format = self._get_response_format(PatientDataAnswer)
        chat_resp = await agent.run(
            messages[-1].content,
            thread=thread,
            response_format=response_format
        )

        # Parse the response to PatientDataAnswer object
        answer = PatientDataAnswer.model_validate_json(chat_resp.text)
        answer_id = str(uuid4())

        # Save PatientDataAnswer
        artifact_id = ChatArtifactIdentifier(
            conversation_id=self.chat_ctx.conversation_id,
            patient_id=patient_id,
            filename=ChatArtifactFilename.PATIENT_DATA_ANSWERS
        )
        try:
            answers_artifact = await self.data_access.chat_artifact_accessor.read(artifact_id)
            answers = json.loads(answers_artifact.data.decode('utf-8'))
            answers[answer_id] = chat_resp.text
        except ResourceNotFoundError:
            answers = {answer_id: chat_resp.text}
        await self.data_access.chat_artifact_accessor.write(
            ChatArtifact(artifact_id, data=json.dumps(answers).encode('utf-8'))
        )

        # Format the timeline for display
        response = f"{answer.text}\n\n**Sources**:\n"
        indent = " " * 4
        for src_idx, src in enumerate(answer.sources):
            note_url = get_patient_data_answer_source_url(conversation_id, patient_id, answer_id, src_idx)
            source_text = " ".join(src.sentences) if src.sentences else "No text provided"
            shortened_source_text = textwrap.shorten(source_text, width=160, placeholder="\u2026")
            response += f"{indent}- Source: [{shortened_source_text}]({note_url})\n"
        logger.info(f"Created answer for {patient_id}: {response}")

        return response

    @staticmethod
    def _get_response_format(response_format):
        """Helper method to configure response format for structured output.
        In Agent Framework, response_format can be passed directly to agent.run()."""
        return response_format
