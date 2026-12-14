
import os
import re

from smolagents import (
    CodeAgent,
    OpenAIServerModel,
    DuckDuckGoSearchTool,
    PythonInterpreterTool,
)


class BasicAgent:

    def __init__(self):

        print("Initializing GAIA Agent...")

        api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. "
                "Add it in Hugging Face Space Secrets."
            )

        self.model = OpenAIServerModel(
            model_id="openrouter/free",
            api_base="https://openrouter.ai/api/v1",
            api_key=api_key,
            temperature=0.1,
            max_tokens=2048,
        )

        self.search_tool = DuckDuckGoSearchTool(
            max_results=5
        )

        self.python_tool = PythonInterpreterTool()

        self.agent = CodeAgent(
            tools=[
                self.search_tool,
                self.python_tool,
            ],
            model=self.model,
            add_base_tools=False,
            max_steps=8,
        )

        print("GAIA Agent initialized successfully.")

    def __call__(self, question: str) -> str:

        print(f"Solving question: {question[:100]}")

        prompt = f"""
You are an expert AI research agent solving GAIA benchmark questions.

Instructions:
1. Understand the question carefully.
2. Break complex questions into smaller steps.
3. Use web search when necessary.
4. Use Python for calculations and verification.
5. Do not invent facts.
6. Follow the exact answer format requested.

Return only the final answer.
Do not include explanations.
Avoid unnecessary units or commas in numerical answers.

Question:
{question}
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

            answer = answer.strip().strip('"').strip("'")

            print(f"Final answer: {answer}")

            return answer

        except Exception as e:

            print(f"Agent execution failed: {e}")

            raise RuntimeError(
                f"Unable to solve question: {e}"
            ) from e
