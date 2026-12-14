
import os
import re
import requests
import tempfile

from smolagents import (
    CodeAgent,
    OpenAIServerModel,
    DuckDuckGoSearchTool,
    PythonInterpreterTool,
    SpeechToTextTool,
    tool,
)

API_URL = "https://agents-course-unit4-scoring.hf.space"


@tool
def get_gaia_file(task_id: str) -> str:
    """
    Download an attachment belonging to a GAIA question.

    Args:
        task_id: The GAIA task ID.

    Returns:
        Local path to the downloaded attachment.
    """
    url = f"{API_URL}/files/{task_id}"
    response = requests.get(url, timeout=45)

    if response.status_code == 404:
        return "Attachment unavailable from the GAIA API."

    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    extension = ".mp3"

    if "image" in content_type:
        extension = ".png"
    elif "pdf" in content_type:
        extension = ".pdf"
    elif "spreadsheet" in content_type:
        extension = ".xlsx"
    elif "audio" in content_type:
        extension = ".mp3"

    with tempfile.NamedTemporaryFile(
        suffix=extension, delete=False
    ) as file:
        file.write(response.content)
        return file.name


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
                get_gaia_file,
                SpeechToTextTool(),
            ],
            model=self.model,
            add_base_tools=False,
            max_steps=12,
        )

        print("GAIA Agent initialized successfully.")

    def __call__(self, question: str, task_id=None) -> str:

        attachment_instruction = ""

        if task_id:
            attachment_instruction = f"""
The GAIA task ID is: {task_id}

If the question references an attachment:
1. Call get_gaia_file("{task_id}").
2. If a local file path is returned, inspect the file.
3. For audio, call the transcriber using that local path.
4. Use the extracted information to answer.
5. If the attachment is unavailable, do not invent its contents.
"""

        prompt = f"""
You are an expert GAIA benchmark research agent.

1. Understand the question.
2. Search the web when necessary.
3. Use Python for calculations.
4. Use attachments when available.
5. Transcribe audio when necessary.
6. Never invent facts.
7. Follow the exact requested answer format.

Return only the final answer, without explanations.

Question:
{question}

{attachment_instruction}
"""

        print(f"Solving question: {question[:100]}")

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
            raise RuntimeError(str(e)) from e
