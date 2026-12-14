
import os
import re

from smolagents import (
    CodeAgent,
    OpenAIServerModel,
    DuckDuckGoSearchTool,
    PythonInterpreterTool,
    SpeechToTextTool,
)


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
                SpeechToTextTool(),
            ],
            model=self.model,
            add_base_tools=False,
            max_steps=12,
        )

        print("GAIA Agent initialized successfully.")

    def __call__(self, question: str, task_id=None) -> str:

        print(f"Solving question: {question[:100]}")

        attachment_info = ""

        if task_id:
            attachment_info = (
                f"\nAttached file URL: "
                f"https://agents-course-unit4-scoring.hf.space/files/{task_id}"
                "\nIf the question requires the attached audio, use "
                "the speech-to-text tool to transcribe it."
            )

        prompt = f"""
You are an expert GAIA benchmark research agent.

1. Understand the question carefully.
2. Use web search for factual research.
3. Use Python for calculations.
4. Use speech-to-text for audio attachments.
5. Use the attachment whenever the question refers to it.
6. Never invent missing information.
7. Follow the exact requested answer format.

Return only the final answer.

Question:
{question}
{attachment_info}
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
