
import os
import re

from smolagents import (
    CodeAgent,
    InferenceClientModel,
    DuckDuckGoSearchTool,
    PythonInterpreterTool,
)


class BasicAgent:
    """
    GAIA question-solving agent using smolagents.
    """

    def __init__(self):

        print("Initializing GAIA Agent...")

        # Read Hugging Face token from Space Secrets
        hf_token = os.environ.get("HF_TOKEN")

        if not hf_token:
            raise ValueError(
                "HF_TOKEN secret is missing. "
                "Add it in Hugging Face Space Settings."
            )

        # Initialize the LLM
        self.model = InferenceClientModel(
            model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
            token=hf_token,
        )

        # Initialize tools
        self.search_tool = DuckDuckGoSearchTool(
            max_results=5
        )

        self.python_tool = PythonInterpreterTool()

        # Create the reasoning agent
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

Your task is to find the correct answer using reasoning and available tools.

INSTRUCTIONS:

1. Understand exactly what the question asks.
2. Break complex questions into smaller steps.
3. Use web search for factual information when necessary.
4. Use Python for calculations, data processing and verification.
5. Cross-check important facts using reliable sources.
6. Do not invent facts or make unsupported assumptions.
7. Follow the exact output format requested in the question.

FINAL ANSWER RULES:

- Return only the final answer.
- Do not include explanations or reasoning.
- Do not write "FINAL ANSWER:".
- For numerical answers, avoid units or commas unless requested.
- For names and places, use the exact requested spelling.
- For lists, use the requested comma-separated format.
- Keep the answer as short as possible.

QUESTION:
{question}
"""

        try:

            result = self.agent.run(prompt)

            answer = str(result).strip()

            # Remove common answer prefixes if generated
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
