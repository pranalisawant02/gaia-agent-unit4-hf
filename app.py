
import os
import spaces
import gradio as gr
import requests
import pandas as pd

from agent import BasicAgent


# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


# --- GAIA Evaluation Function ---

@spaces.GPU(duration=60)
def run_and_submit_all(profile: gr.OAuthProfile | None):

    """
    Fetches GAIA questions, runs the intelligent agent,
    submits answers and displays evaluation results.
    """

    space_id = os.getenv("SPACE_ID")

    # 1. Check Hugging Face Login
    if not profile:
        return "Please login to Hugging Face first.", None

    username = profile.username
    print(f"Logged in user: {username}")

    questions_url = f"{DEFAULT_API_URL}/questions"
    submit_url = f"{DEFAULT_API_URL}/submit"

    # 2. Initialize Agent
    try:
        agent = BasicAgent()
        print("GAIA Agent initialized successfully.")

    except Exception as e:
        print(f"Agent initialization failed: {e}")
        return f"Agent initialization failed: {e}", None

    agent_code = (
        f"https://huggingface.co/spaces/{space_id}/tree/main"
        if space_id
        else "Local execution"
    )

    # 3. Fetch GAIA Questions
    print(f"Fetching questions from: {questions_url}")

    try:
        response = requests.get(
            questions_url,
            timeout=30
        )

        response.raise_for_status()
        questions_data = response.json()

        if not questions_data:
            return "No GAIA questions received.", None

        print(f"Received {len(questions_data)} questions.")

    except Exception as e:
        print(f"Question fetching failed: {e}")
        return f"Unable to fetch questions: {e}", None

    # 4. Run Agent on Each Question
    results_log = []
    answers_payload = []

    for index, item in enumerate(questions_data, start=1):

        task_id = item.get("task_id")
        question_text = item.get("question")

        if not task_id or question_text is None:
            continue

        print(f"\nProcessing question {index}/{len(questions_data)}")

        try:
            submitted_answer = agent(question_text)

            submitted_answer = str(submitted_answer).strip()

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

            print(f"Answer generated: {submitted_answer}")

        except Exception as e:

            print(f"Error processing task {task_id}: {e}")

            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": f"AGENT ERROR: {e}"
            })

    # 5. Check Generated Answers
    if not answers_payload:

        return (
            "Agent could not generate any answers.",
            pd.DataFrame(results_log)
        )

    print(f"Generated {len(answers_payload)} answers.")

    # 6. Prepare Submission
    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers_payload
    }

    # 7. Submit Answers to GAIA Evaluation API
    print(f"Submitting answers to: {submit_url}")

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

        print(final_status)

        return final_status, pd.DataFrame(results_log)

    except requests.exceptions.HTTPError as e:

        error_message = (
            f"Submission failed. HTTP status: "
            f"{e.response.status_code}"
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


# --- Gradio Interface ---

with gr.Blocks() as demo:

    gr.Markdown("# GAIA Intelligent Agent Evaluation")

    gr.Markdown(
        """
        ### Project: GAIA Question-Solving Agent

        This application uses a tool-enabled AI agent to solve
        questions from the GAIA benchmark.

        **Workflow:**

        1. Login to Hugging Face.
        2. Fetch GAIA evaluation questions.
        3. Run the intelligent agent on each question.
        4. Generate final answers.
        5. Submit answers to the evaluation API.
        6. Display the evaluation score.

        ---
        """
    )

    gr.LoginButton()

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
        outputs=[
            status_output,
            results_table
        ]
    )


# --- Application Startup ---

if __name__ == "__main__":

    print("Starting GAIA Intelligent Agent...")

    print(f"SPACE_ID: {os.getenv('SPACE_ID', 'Not found')}")

    print("Launching Gradio interface...")

    demo.launch(
        debug=True,
        share=False
    )
