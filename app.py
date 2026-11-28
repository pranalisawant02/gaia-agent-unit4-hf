
import os
import spaces
import gradio as gr
import requests
import inspect
import pandas as pd

# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


# --- Basic Agent Definition ---
# We will implement our actual GAIA-solving logic here.

class BasicAgent:

    def __init__(self):
        print("BasicAgent initialized.")

    def __call__(self, question: str) -> str:
        print(f"Agent received question: {question[:50]}...")

        fixed_answer = "This is a default answer."

        print(f"Agent returning answer: {fixed_answer}")
        return fixed_answer


# --- Fetch Questions, Run Agent and Submit Answers ---

@spaces.GPU(duration=60)
def run_and_submit_all(profile: gr.OAuthProfile | None):

    """
    Fetches all questions, runs the BasicAgent on them,
    submits all answers, and displays the results.
    """

    # --- Determine Hugging Face Space Information ---

    space_id = os.getenv("SPACE_ID")

    if profile:
        username = f"{profile.username}"
        print(f"User logged in: {username}")
    else:
        print("User not logged in.")
        return "Please Login to Hugging Face with the button.", None

    api_url = DEFAULT_API_URL

    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    # --- 1. Initialize Agent ---

    try:
        agent = BasicAgent()

    except Exception as e:
        print(f"Error initializing agent: {e}")
        return f"Error initializing agent: {e}", None

    agent_code = (
        f"https://huggingface.co/spaces/{space_id}/tree/main"
    )

    print(f"Agent code URL: {agent_code}")

    # --- 2. Fetch Questions ---

    print(f"Fetching questions from: {questions_url}")

    try:
        response = requests.get(
            questions_url,
            timeout=15
        )

        response.raise_for_status()

        questions_data = response.json()

        if not questions_data:
            print("Fetched questions list is empty.")
            return "Fetched questions list is empty or invalid format.", None

        print(f"Fetched {len(questions_data)} questions.")

    except requests.exceptions.RequestException as e:
        print(f"Error fetching questions: {e}")
        return f"Error fetching questions: {e}", None

    except requests.exceptions.JSONDecodeError as e:
        print(f"Error decoding JSON response: {e}")
        print(f"Response text: {response.text[:500]}")
        return f"Error decoding server response: {e}", None

    except Exception as e:
        print(f"Unexpected error fetching questions: {e}")
        return f"Unexpected error fetching questions: {e}", None

    # --- 3. Run Agent on Questions ---

    results_log = []
    answers_payload = []

    print(f"Running agent on {len(questions_data)} questions...")

    for item in questions_data:

        task_id = item.get("task_id")
        question_text = item.get("question")

        if not task_id or question_text is None:
            print(f"Skipping invalid question: {item}")
            continue

        try:
            submitted_answer = agent(question_text)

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

            print(f"Error running agent on task {task_id}: {e}")

            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": f"AGENT ERROR: {e}"
            })

    if not answers_payload:

        print("Agent did not produce any answers.")

        return (
            "Agent did not produce any answers to submit.",
            pd.DataFrame(results_log)
        )

    # --- 4. Prepare Submission ---

    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers_payload
    }

    status_update = (
        f"Agent finished. Submitting {len(answers_payload)} "
        f"answers for user '{username}'..."
    )

    print(status_update)

    # --- 5. Submit Answers ---

    print(f"Submitting answers to: {submit_url}")

    try:

        response = requests.post(
            submit_url,
            json=submission_data,
            timeout=60
        )

        response.raise_for_status()

        result_data = response.json()

        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/"
            f"{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )

        print("Submission successful.")

        results_df = pd.DataFrame(results_log)

        return final_status, results_df

    except requests.exceptions.HTTPError as e:

        error_detail = (
            f"Server responded with status {e.response.status_code}."
        )

        try:
            error_json = e.response.json()

            error_detail += (
                f" Detail: {error_json.get('detail', e.response.text)}"
            )

        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"

        status_message = f"Submission Failed: {error_detail}"

        print(status_message)

        return status_message, pd.DataFrame(results_log)

    except requests.exceptions.Timeout:

        status_message = "Submission Failed: The request timed out."

        print(status_message)

        return status_message, pd.DataFrame(results_log)

    except requests.exceptions.RequestException as e:

        status_message = f"Submission Failed: Network error - {e}"

        print(status_message)

        return status_message, pd.DataFrame(results_log)

    except Exception as e:

        status_message = f"Unexpected submission error: {e}"

        print(status_message)

        return status_message, pd.DataFrame(results_log)


# --- Build Gradio Interface ---

with gr.Blocks() as demo:

    gr.Markdown("# GAIA Agent Evaluation Runner")

    gr.Markdown(
        """
        ## Instructions

        1. Log in to Hugging Face using the login button.
        2. Click the Run Evaluation & Submit All Answers button.
        3. The agent fetches GAIA questions.
        4. The agent generates answers.
        5. Answers are submitted to the evaluation API.
        6. The final score and results are displayed.

        ---
        **Note:** This is the starter implementation.
        The default agent will be replaced with an intelligent
        tool-using agent.
        """
    )

    gr.LoginButton()

    run_button = gr.Button(
        "Run Evaluation & Submit All Answers"
    )

    status_output = gr.Textbox(
        label="Run Status / Submission Result",
        lines=5,
        interactive=False
    )

    results_table = gr.DataFrame(
        label="Questions and Agent Answers",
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

    print("\n" + "-" * 30 + " App Starting " + "-" * 30)

    space_host_startup = os.getenv("SPACE_HOST")
    space_id_startup = os.getenv("SPACE_ID")

    if space_host_startup:

        print(f"SPACE_HOST found: {space_host_startup}")

        print(
            f"Runtime URL: https://{space_host_startup}.hf.space"
        )

    else:
        print("SPACE_HOST environment variable not found.")

    if space_id_startup:

        print(f"SPACE_ID found: {space_id_startup}")

        print(
            f"Repo URL: https://huggingface.co/spaces/{space_id_startup}"
        )

        print(
            f"Repo Tree URL: https://huggingface.co/spaces/{space_id_startup}/tree/main"
        )

    else:
        print("SPACE_ID environment variable not found.")

    print("-" * 60)

    print("Launching GAIA Agent Evaluation Interface...")

    demo.launch(
        debug=True,
        share=False
    )
