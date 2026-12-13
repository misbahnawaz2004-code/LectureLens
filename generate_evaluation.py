
import os
import glob
import json
import csv

from pypdf import PdfReader
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("GROQ_API_KEY not found in .env file.")
    exit()

client = Groq(api_key=api_key)

pdf_files = sorted(glob.glob("SPM Lecture *.pdf"))

if not pdf_files:
    print("No SPM lecture PDFs found.")
    exit()

all_text = ""

for pdf_file in pdf_files:
    reader = PdfReader(pdf_file)

    all_text += f"\n\nLECTURE: {pdf_file}\n"

    for number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if page_text.strip():
            all_text += f"\nSlide {number}:\n{page_text}\n"

all_text = all_text[:15000]

if not all_text.strip():
    print("No lecture text could be extracted.")
    exit()

prompt = f"""
Use ONLY the lecture content below.

Create exactly 20 different university-level questions and correct answers.

Include:
- Definitions
- Important concepts
- Methods
- Formulas, if available

Do not invent information.
Keep answers clear and concise.

Return valid JSON:
{{
  "questions": [
    {{
      "question": "Question",
      "expected_answer": "Correct answer"
    }}
  ]
}}

Lecture content:
{all_text}
"""

try:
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

    result = response.choices[0].message.content
    data = json.loads(result)

    questions = data.get("questions", [])

    if len(questions) < 20:
        print("AI generated fewer than 20 questions.")
        print("Generated:", len(questions))
        exit()

    questions = questions[:20]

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

        for item in questions:
            writer.writerow({
                "Question": item.get("question", ""),
                "Expected Answer": item.get("expected_answer", ""),
                "AI Answer": "",
                "Score": ""
            })

    print("20 evaluation questions generated successfully!")
    print("Open evaluation_questions.csv and review the answers.")

except Exception as e:
    print("Error:", e)
