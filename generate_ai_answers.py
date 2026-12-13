
import os
import csv
import json
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("GROQ_API_KEY not found.")
    exit()

client = Groq(api_key=api_key)

try:
    with open("spm_lecture_text.txt", "r", encoding="utf-8") as file:
        lecture_text = file.read()

    if not lecture_text.strip():
        print("Lecture text file is empty.")
        exit()

    with open("evaluation_questions.csv", "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if len(rows) != 20:
        print("Expected 20 questions, found:", len(rows))
        exit()

    questions = [
        {
            "id": i + 1,
            "question": row["Question"]
        }
        for i, row in enumerate(rows)
    ]

    prompt = f"""
You are an AI study assistant being evaluated.

Answer each question using ONLY the lecture content.
Do not use outside knowledge.
If the lecture does not contain the answer, say:
"Information not found in the provided lecture."

Keep answers clear and concise.

Return valid JSON in this format:
{{
  "answers": [
    {{
      "id": 1,
      "answer": "Answer here"
    }}
  ]
}}

Questions:
{json.dumps(questions, ensure_ascii=False)}

Lecture content:
{lecture_text[:12000]}
"""

    start_time = time.time()

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=4000,
        response_format={"type": "json_object"}
    )

    end_time = time.time()

    result = json.loads(response.choices[0].message.content)
    answers = result.get("answers", [])

    answer_map = {
        item["id"]: item["answer"]
        for item in answers
    }

    for i, row in enumerate(rows, start=1):
        row["AI Answer"] = answer_map.get(i, "Answer not generated.")

    with open(
        "evaluation_questions.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Question",
                "Expected Answer",
                "AI Answer",
                "Score"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    latency = round(end_time - start_time, 2)

    usage = response.usage

    with open("evaluation_metrics.txt", "w", encoding="utf-8") as file:
        file.write("Prompt Version: 1.0\n")
        file.write("Model: openai/gpt-oss-120b\n")
        file.write(f"Questions: {len(rows)}\n")
        file.write(f"Latency: {latency} seconds\n")
        file.write(f"Input Tokens: {usage.prompt_tokens}\n")
        file.write(f"Output Tokens: {usage.completion_tokens}\n")
        file.write(f"Total Tokens: {usage.total_tokens}\n")

    print("AI answers generated successfully!")
    print("Latency:", latency, "seconds")
    print("Evaluation metrics saved.")

except Exception as e:
    print("Error:", e)
