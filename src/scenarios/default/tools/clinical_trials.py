# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import logging
import os

import aiohttp


from data_models.app_context import AppContext
from data_models.chat_context import ChatContext
from data_models.plugin_configuration import PluginConfiguration

logger = logging.getLogger(__name__)
PROMPT = """Analyze the structured patient data and compare it against the clinical trial eligibility criteria. First, respond with “Yes” if the patient meets all eligibility criteria or “No” if they do not.

Then, provide a clear and concise explanation outlining all the factors that contribute to this determination. Consider relevant aspects such as age, medical history, past and current treatments, histology, staging, biomarkers, comorbidities, and any other critical eligibility parameters provided in the structured data.

Ensure the analysis accounts for complex scenarios with multiple variables, providing a logical and well-reasoned justification for the eligibility decision. The response should be informative, flexible, and comprehensive, allowing for nuanced considerations that might influence the patient’s eligibility.

The treatment mentioned in the structured patient attributes is complete and there are not other treatments given.

The goal is to support healthcare professionals by delivering a detailed yet efficient assessment that aids in clinical decision-making regarding trial enrollment.
"""

CLINICAL_TRIALS_SEARCH_QUERY = """
You are a helpful assistant designed to generate free text search queries for ClinicalTrials.gov based on patient attributes. When given specific patient information, you will construct a query that maximizes the chances of finding relevant clinical trials.

**Instructions:**

1. Identify the key attributes of the patient's condition, including disease stage, primary site, histology, and biomarkers.
2. Construct a search query using free text that includes variations and synonyms for these attributes to ensure comprehensive search results.
3. Focus only on positive attributes. Ignore negative attributes such as negetive biomarkers.
4. Ensure the query is formatted to match terms that might appear in clinical trial descriptions.
5. Use logical operators (AND, OR) to combine different attributes effectively. Make sure the query conforms to the ESSIE expression syntax.

**Example:**

*Patient Attributes:*
- Staging: Likely stage IV disease
- Primary Site: Lung
- Histology: Non-small cell lung carcinoma, adenocarcinoma type
- Biomarkers: EGFR mutation, TP53 mutation, RTK mutation

*Generated Query:*
```
("stage IV" OR "stage 4" OR metastatic) AND "lung cancer" AND "non-small cell" AND "adenocarcinoma" AND (EGFR OR TP53 OR RTK)
```

Given the patient's attributes, generate a search query following the example above. Only output the query.
"""


def create_plugin(plugin_config: PluginConfiguration):
    return ClinicalTrialsPlugin(
        chat_ctx=plugin_config.chat_ctx,
        app_ctx=plugin_config.app_ctx
    )


class ClinicalTrialsPlugin:
    def __init__(self, chat_ctx: ChatContext, app_ctx: AppContext):
        self.root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.clinical_trial_url = "https://clinicaltrials.gov/api/v2/studies/"
        self.clinical_trial_display = "https://clinicaltrials.gov/study/"
        self.chat_ctx = chat_ctx
        self.app_ctx = app_ctx

    async def generate_clinical_trial_search_criteria(self, biomarkers: list[str], histology: str, staging: str):
        """
        Generates a search query that can be used to call the clinical trial API on https://clinicaltrials.gov.

        Args:
            biomarkers (str): The biomarkers information of the patient.
            histology (str): The histology information of the patient.
            staging (str): The staging information of the patient.
        """
        # This method needs to be updated to use Agent Framework chat completion
        # For now, return a placeholder until the chat client is properly initialized
        logger.warning("generate_clinical_trial_search_criteria needs Agent Framework chat client implementation")
        return f'"{staging}" AND "{histology}" AND (' + ' OR '.join(biomarkers) + ')'

    async def search_clinical_trials(self, clinical_trials_query: str, age: str, biomarkers: list[str], histology: str, staging: str, ecog_performance_status: str, first_line_treatment: str, second_line_treatment: str) -> str:
        """
        Asynchronously searches for clinical trials based on patient data and returns a response for each trial, indicating Yes/No if the patient meets all eligibility criteria. Additionally provides an exaplanation as to why.

        Args:
            clinical_trials_query(str): The search query for clinical trials.
            age(str): The age of the patient.
            biomarkers(str): The biomarkers information of the patient.
            histology(str): The histology information of the patient.
            staging(str): The staging information of the patient.
            ecog_performance_status(str): The ECOG performance status of the patient.
            first_line_treatment(str): The first line treatment information of the patient.
            second_line_treatment(str): The second line treatment information of the patient.

        Returns:
            str: A JSON string containing the responses for each clinical trial.
        """
        structured_patient_data = {
            'biomarkers': biomarkers,
            'histology': histology,
            'staging': staging,
            'ecog performance status': ecog_performance_status,
            'first line treatment': first_line_treatment,
            'second line treatment': second_line_treatment,
            'age': age,
        }

        params = {
            "query.term": clinical_trials_query,
            "pageSize": 50,
            "filter.overallStatus": "RECRUITING",
            "fields": "ConditionsModule|EligibilityModule|IdentificationModule"
        }
        async with aiohttp.ClientSession() as session:
            async with session.get("https://clinicaltrials.gov/api/v2/studies", params=params) as resp:
                resp.raise_for_status()
                result = await resp.json()

        logger.info(f"Clinical trials found: {len(result["studies"])}")

        # This method needs to be updated to use Agent Framework chat completion
        # For now, return basic matching without LLM analysis
        logger.warning("search_clinical_trials needs Agent Framework chat client implementation for LLM-based eligibility analysis")
        
        chat_completion_responses = []
        for trial in result["studies"]:
            # Placeholder response without LLM call
            eligibility_check = "Requires manual review - LLM analysis not yet implemented with Agent Framework"
            chat_completion_responses.append(eligibility_check)

        trial_dict_results = {
            trial["protocolSection"]["identificationModule"]["nctId"]:
            {
                "eligibility": chat_completion_responses[idx],
                "title": trial["protocolSection"]["identificationModule"]["briefTitle"]
            }
            for idx, trial in enumerate(result["studies"])
        }

        return json.dumps(trial_dict_results, indent=4)

    async def display_more_information_about_a_trial(self, trial: str) -> str:
        """
        Fetches and displays more information about a specific clinical trial.
        This method retrieves detailed information about a specified clinical trial.

        Args:
            trial(str): The identifier of the clinical trial to fetch information for .
        Returns:
            str: A summary of the clinical trial information.
        """

        async with aiohttp.ClientSession() as session:
            async with session.get(self.clinical_trial_url + trial) as resp:
                resp.raise_for_status()
                result = await resp.json()

        # This method needs to be updated to use Agent Framework chat completion
        logger.warning("display_more_information_about_a_trial needs Agent Framework chat client implementation")
        chat_completion_response = json.dumps(result, indent=2)  # Return raw data for now
        self.chat_ctx.display_clinical_trials.append(
            self.clinical_trial_display + trial)
        return str(chat_completion_response)
