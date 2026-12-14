
import os
import re
import requests

from smolagents import (
    CodeAgent,
    OpenAIServerModel,
    DuckDuckGoSearchTool,
    PythonInterpreterTool,
    SpeechToTextTool,
    VisitWebpageTool,
    tool,
)

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


@tool
def get_gaia_file(task_id: str) -> str:
    """
    Download the attachment associated with a GAIA task.

    Args:
        task_id: The task ID of the GAIA question.

    Returns:
        Local path of the downloaded file.
    """
    url = f"{DEFAULT_API_URL}/files/{task_id}"

    response = requests.get(url, timeout=60)

    if response.status_code == 404:
        return "ERROR: Attachment is unavailable from the GAIA file endpoint."

    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    extension = ".bin"

    if "audio" in content_type:
        extension = ".mp3"
    elif "image" in content_type:
        extension = ".png"
    elif "pdf" in content_type:
        extension = ".pdf"
    elif "spreadsheet" in content_type or "excel" in content_type:
        extension = ".xlsx"

    filename = f"/tmp/gaia_{task_id}{extension}"

    with open(filename, "wb") as file:
        file.write(response.content)

    return filename


class BasicAgent:

    def __init__(self):
        print("Initializing GAIA Agent...")

        api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is missing.")

        self.model = OpenAIServerModel(
            model_id="openrouter/free",
            api_base="https://openrouter.ai/api/v1",
            api_key=api_key,
            temperature=0.1,
            max_tokens=2048,
        )

        self.agent = CodeAgent(
            tools=[
                DuckDuckGoSearchTool(max_results=5),
                PythonInterpreterTool(),
                VisitWebpageTool(),
                get_gaia_file,
                SpeechToTextTool(),
            ],
            model=self.model,
            add_base_tools=False,
            max_steps=12,
        )

        print("GAIA Agent initialized successfully.")

    def __call__(self, question: str, task_id=None) -> str:

        print(f"Solving question: {question[:100]}")

        attachment_instruction = ""

        if task_id:
            attachment_instruction = f"""
This question has an associated attachment.
Its task ID is: {task_id}

Use get_gaia_file(task_id="{task_id}") to download it.
If it is audio, use the transcriber tool with the returned local path.
Read the actual attachment before answering.
If the file cannot be downloaded, do not invent its contents.
"""

        prompt = f"""
You are an expert GAIA benchmark research agent.

Instructions:
1. Understand the question carefully.
2. Use web search for factual research.
3. Use Python for calculations.
4. Download and inspect attachments when required.
5. Use speech-to-text for audio files.
6. Never invent facts.
7. Follow the exact requested answer format.
8. Return only the final answer, without explanations.

Question:
{question}

{attachment_instruction}
"""

        try:
            result = self.agent.run(prompt)

            answer = str(result).strip()

            answer = re.sub(
                r"^(FINAL ANSWER|Answer)\s*:\s*",
                "",
                answer,
                flags=re.IGNORECASE,
            )

            return answer.strip().strip('"').strip("'")

        except Exception as e:
            print(f"Agent execution failed: {e}")
            raise RuntimeError(
                f"Unable to solve question: {e}"
            ) from e
