
import os
import spaces
import gradio as gr
import requests
import pandas as pd

from agent import BasicAgent


DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


# ---------------- TEST AGENT ----------------

@spaces.GPU(duration=60)
def test_agent():
    try:
        agent = BasicAgent()

        question = "What is 25 multiplied by 16?"
        answer = agent(question)

        return (
            "Test completed successfully!\n"
            f"Question: {question}\n"
            f"Agent Answer: {answer}"
        )

    except Exception as e:
        return f"Agent test failed:\n{str(e)}"


# ---------------- GAIA EVALUATION ----------------

@spaces.GPU(duration=60)
def run_and_submit_all(profile: gr.OAuthProfile | None):

    space_id = os.getenv("SPACE_ID")

    if not profile:
        return "Please login to Hugging Face first.", None

    username = profile.username

    try:
        agent = BasicAgent()
    except Exception as e:
        return f"Agent initialization failed: {e}", None

    agent_code = (
        f"https://huggingface.co/spaces/{space_id}/tree/main"
        if space_id else "Local execution"
    )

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
            answer = str(agent(question_text)).strip()

            if not answer:
                answer = "No answer generated."

            answers_payload.append({
                "task_id": task_id,
                "submitted_answer": answer
            })

            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": answer
            })

        except Exception as e:
            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": f"AGENT ERROR: {e}"
            })

    if not answers_payload:
        return "Agent could not generate any answers.", pd.DataFrame(results_log)

    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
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
            f"User: {result_data.get('username', username)}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}%\n"
            f"Correct Answers: {result_data.get('correct_count', '?')}/"
            f"{result_data.get('total_attempted', '?')}\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )

        return final_status, pd.DataFrame(results_log)

    except requests.exceptions.HTTPError as e:
        return (
            f"Submission failed: HTTP {e.response.status_code}\n"
            f"{e.response.text[:500]}",
            pd.DataFrame(results_log)
        )

    except requests.exceptions.Timeout:
        return "Submission failed: Request timed out.", pd.DataFrame(results_log)

    except Exception as e:
        return f"Unexpected submission error: {e}", pd.DataFrame(results_log)


# ---------------- GRADIO INTERFACE ----------------

with gr.Blocks() as demo:

    gr.Markdown("# GAIA Intelligent Agent Evaluation")

    gr.Markdown(
        """
        ### Project: GAIA Question-Solving Agent

        This application uses a tool-enabled AI agent to solve
        questions from the GAIA benchmark.

        **Workflow:**
        1. Login to Hugging Face.
        2. Test the agent independently.
        3. Run the GAIA evaluation.
        4. Submit answers and view your score.
        """
    )

    gr.LoginButton()

    gr.Markdown("### Step 1: Test Your Agent")

    test_button = gr.Button(
        "Test Agent",
        variant="secondary"
    )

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

    print("Starting GAIA Intelligent Agent...")

    demo.launch(
        debug=True,
        share=False
    )
