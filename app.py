
import os
import gradio as gr
import requests
import pandas as pd

from agent import BasicAgent


DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
HF_USERNAME = "pranalisawant"
AGENT_CODE_URL = (
    "https://huggingface.co/spaces/"
    "pranalisawant/gaia-agent-unit4/tree/main"
)


def test_agent():
    try:
        print("Starting independent agent test...")
        agent = BasicAgent()

        question = "What is 25 multiplied by 16?"
        answer = agent(question)

        return (
            "Agent test completed!\n\n"
            f"Question: {question}\n"
            f"Agent Answer: {answer}"
        )

    except Exception as e:
        print(f"Agent test failed: {e}")
        return f"Agent test failed:\n{str(e)}"


def run_and_submit_all():
    print(f"Running evaluation for: {HF_USERNAME}")

    try:
        agent = BasicAgent()
    except Exception as e:
        return f"Agent initialization failed: {e}", None

    questions_url = f"{DEFAULT_API_URL}/questions"
    submit_url = f"{DEFAULT_API_URL}/submit"

    try:
        response = requests.get(questions_url, timeout=30)
        response.raise_for_status()
        questions_data = response.json()

        if not questions_data:
            return "No GAIA questions received.", None

    except Exception as e:
        return f"Unable to fetch questions: {e}", None

    results_log = []
    answers_payload = []

    for index, item in enumerate(questions_data, start=1):
        task_id = item.get("task_id")
        question_text = item.get("question")

        if not task_id or question_text is None:
            continue

        try:
            print(f"Solving question {index}...")
            submitted_answer = str(agent(question_text)).strip()

            if not submitted_answer:
                submitted_answer = "No answer generated."

            answers_payload.append({
                "task_id": task_id,
                "submitted_answer": submitted_answer
            })

            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": submitted_answer
            })

        except Exception as e:
            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": f"AGENT ERROR: {e}"
            })

    if not answers_payload:
        return (
            "Agent could not generate any answers.",
            pd.DataFrame(results_log)
        )

    submission_data = {
        "username": HF_USERNAME,
        "agent_code": AGENT_CODE_URL,
        "answers": answers_payload
    }

    try:
        response = requests.post(
            submit_url,
            json=submission_data,
            timeout=120
        )
        response.raise_for_status()
        result_data = response.json()

        final_status = (
            "Submission Successful!\n"
            f"User: {result_data.get('username', HF_USERNAME)}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}%\n"
            f"Correct Answers: {result_data.get('correct_count', '?')}/"
            f"{result_data.get('total_attempted', '?')}\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )

        return final_status, pd.DataFrame(results_log)

    except requests.exceptions.HTTPError as e:
        error_message = (
            f"Submission failed. HTTP status: {e.response.status_code}"
        )
        try:
            error_message += f"\nDetails: {e.response.json()}"
        except Exception:
            error_message += f"\n{e.response.text[:500]}"

        return error_message, pd.DataFrame(results_log)

    except requests.exceptions.Timeout:
        return (
            "Submission failed: Request timed out.",
            pd.DataFrame(results_log)
        )

    except Exception as e:
        return (
            f"Unexpected submission error: {e}",
            pd.DataFrame(results_log)
        )


with gr.Blocks() as demo:

    gr.Markdown("# GAIA Intelligent Agent Evaluation")

    gr.Markdown(
        """
        ### Project: GAIA Question-Solving Agent

        This application uses a tool-enabled AI agent to solve
        questions from the GAIA benchmark.

        **Workflow:**
        1. Test the agent independently.
        2. Fetch GAIA evaluation questions.
        3. Generate answers using the agent.
        4. Submit answers to the evaluation API.
        5. Display the evaluation score.
        """
    )

    gr.Markdown("### Step 1: Test Your Agent")

    test_button = gr.Button("Test Agent", variant="secondary")
    test_output = gr.Textbox(
        label="Agent Test Result",
        lines=5,
        interactive=False
    )

    test_button.click(
        fn=test_agent,
        outputs=test_output
    )

    gr.Markdown("---")
    gr.Markdown("### Step 2: GAIA Benchmark Evaluation")

    run_button = gr.Button(
        "Run Evaluation & Submit All Answers",
        variant="primary"
    )

    status_output = gr.Textbox(
        label="Evaluation Status",
        lines=6,
        interactive=False
    )

    results_table = gr.DataFrame(
        label="GAIA Questions and Agent Answers",
        wrap=True
    )

    run_button.click(
        fn=run_and_submit_all,
        outputs=[status_output, results_table]
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))

    print("Starting GAIA Intelligent Agent...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
