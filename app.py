
import streamlit as st
import pandas as pd
import joblib
import os
import json

from pypdf import PdfReader
from dotenv import load_dotenv
from groq import Groq


st.set_page_config(
    page_title="Lecture Lens",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F7F6FC;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #EAE7F5;
}

section[data-testid="stSidebar"] h1 {
    color: #6554D9;
}

.hero {
    background: linear-gradient(120deg, #6554D9, #8174EB);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #F0EEFF;
    font-size: 15px;
}

.section-title {
    color: #292344;
    font-size: 23px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

.small-label {
    color: #827C99;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.tool-card {
    background: white;
    border: 1px solid #ECE9F6;
    border-radius: 16px;
    padding: 20px;
    min-height: 145px;
    margin-bottom: 12px;
}

.tool-card h3 {
    color: #342B55;
    font-size: 17px;
    margin-bottom: 8px;
}

.tool-card p {
    color: #77718B;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #ECE9F6;
    padding: 18px;
    border-radius: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #77718B;
}

div[data-testid="stMetricValue"] {
    color: #6554D9;
}

.stButton > button {
    background: #6554D9;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover {
    background: #5140C2;
    color: white;
    border: none;
}

.stDownloadButton > button {
    background: #EEEAFE;
    color: #5140C2;
    border: 1px solid #DDD6FF;
    border-radius: 9px;
    font-weight: 600;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
}

.stTabs [data-baseweb="tab"] {
    background: white;
    border-radius: 8px;
    padding: 10px 18px;
}

div[data-testid="stExpander"] {
    background: white;
    border-radius: 10px;
    border: 1px solid #ECE9F6;
}

.footer {
    text-align: center;
    color: #9690A8;
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: 45px;
}
</style>
""", unsafe_allow_html=True)


# Load API key from Streamlit Cloud Secrets or local .env file
load_dotenv()

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


@st.cache_resource
def load_ml_model():
    return joblib.load("lecture_lens_model.pkl")


@st.cache_resource
def get_groq_client():
    if not GROQ_API_KEY:
        return None
    return Groq(api_key=GROQ_API_KEY)


def generate_ai_response(prompt, max_tokens=3000, json_mode=False):
    client = get_groq_client()

    if client is None:
        return "GROQ_API_KEY nahi mili. Streamlit Cloud Secrets check karo."

    try:
        request_data = {
            "model": "openai/gpt-oss-120b",
            "messages": [
                {
                    "role": "system",
                    "content": """
You are Lecture Lens, a bilingual AI study assistant.
Use only the lecture content provided by the student.
Do not invent facts, definitions, formulas, examples or slide information.
If the answer is not available in the lecture, clearly say that it is not mentioned.
Preserve important technical English terms when explaining in Roman Urdu.
Give clear, detailed and student-friendly explanations.
"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.4
        }

        if json_mode:
            request_data["response_format"] = {
                "type": "json_object"
            }

        response = client.chat.completions.create(**request_data)

        return response.choices[0].message.content

    except Exception as e:
        return f"AI Error: {str(e)}"


def extract_pdf_text(uploaded_file):
    try:
        reader = PdfReader(uploaded_file)
        slides = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            slides.append({
                "Document": uploaded_file.name,
                "Slide Number": page_number,
                "Slide Text": text.strip()
            })

        return slides

    except Exception as e:
        st.error(f"PDF read error in {uploaded_file.name}: {e}")
        return []


def get_priority_data(uploaded_files, model):
    all_slides = []

    for uploaded_file in uploaded_files:
        slides = extract_pdf_text(uploaded_file)

        for slide in slides:
            slide_text = slide["Slide Text"]

            if slide_text.strip():
                try:
                    prediction = model.predict([slide_text])[0]
                except Exception:
                    prediction = "Normal"
            else:
                prediction = "Empty Slide"

            all_slides.append({
                "Document": slide["Document"],
                "Slide Number": slide["Slide Number"],
                "Priority": prediction,
                "Slide Text": slide_text
            })

    return pd.DataFrame(all_slides)


def reset_quiz():
    st.session_state.quiz_data = None
    st.session_state.quiz_answers = {}
    st.session_state.quiz_submitted = False


def generate_quiz(lecture_context):
    prompt = f"""
Create exactly 5 multiple-choice questions from the following lecture.

Rules:
- Questions must be based only on lecture content.
- Each question must have exactly 4 options.
- Only one option must be correct.
- Include a short explanation for the correct answer.
- Avoid questions whose answers are not in the lecture.

Return valid JSON in this format:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["A", "B", "C", "D"],
      "correct_answer": "Correct option text",
      "explanation": "Explanation"
    }}
  ]
}}

Lecture:
{lecture_context[:20000]}
"""

    result = generate_ai_response(
        prompt,
        max_tokens=3500,
        json_mode=True
    )

    try:
        data = json.loads(result)
        questions = data.get("questions", [])

        if len(questions) != 5:
            return None

        for question in questions:
            if (
                not isinstance(question.get("question"), str)
                or not isinstance(question.get("options"), list)
                or len(question["options"]) != 4
                or question.get("correct_answer") not in question["options"]
                or not isinstance(question.get("explanation"), str)
            ):
                return None

        return questions

    except Exception:
        return None


# Initialize session state
if "lecture_df" not in st.session_state:
    st.session_state.lecture_df = None

if "lecture_context" not in st.session_state:
    st.session_state.lecture_context = ""

if "selected_document" not in st.session_state:
    st.session_state.selected_document = None

if "summary_text" not in st.session_state:
    st.session_state.summary_text = ""

if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None

if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}

if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False


# Sidebar navigation
with st.sidebar:
    st.markdown("# 📚 Lecture Lens")
    st.caption("AI Learning Workspace")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Slide Explainer",
            "Ask AI",
            "Smart Notes",
            "Practice Quiz"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Your Study Space")
    st.caption("Upload your lectures and use AI-powered study tools.")

    if st.button("Reset Quiz", use_container_width=True):
        reset_quiz()
        st.rerun()


# Main header
st.markdown("""
<div class="hero">
    <div class="small-label" style="color:#E1DCFF;">AI LEARNING WORKSPACE</div>
    <h1>Learn smarter with AI. ✨</h1>
    <p>Upload your lectures, understand difficult concepts and prepare for exams with Lecture Lens.</p>
</div>
""", unsafe_allow_html=True)


st.info(
    "AI-generated explanations, notes and quizzes may contain errors. "
    "Please verify important information with your original lecture."
)


# DASHBOARD
if page == "Dashboard":

    st.markdown(
        '<div class="section-title">Upload Your Lectures</div>',
        unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        "Choose your lecture PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple PDF lecture files."
    )

    if st.button("Analyze Lectures", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload at least one PDF file.")

        else:
            try:
                model = load_ml_model()

                with st.spinner("Analyzing your lecture slides..."):
                    df = get_priority_data(uploaded_files, model)

                st.session_state.lecture_df = df
                st.session_state.selected_document = None
                st.session_state.lecture_context = ""
                st.session_state.summary_text = ""
                reset_quiz()

                st.success("Lecture analysis completed!")

            except Exception as e:
                st.error(f"Model loading error: {e}")

    df = st.session_state.lecture_df

    if df is not None and not df.empty:

        total_slides = len(df)
        high_count = (df["Priority"] == "High Priority").sum()
        normal_count = (df["Priority"] == "Normal").sum()

        st.markdown(
            '<div class="section-title">Your Lecture Overview</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("📄 Total Slides", total_slides)
        col2.metric("⭐ Important Slides", high_count)
        col3.metric("📘 Normal Slides", normal_count)

        st.markdown(
            '<div class="section-title">Slide Priority Analysis</div>',
            unsafe_allow_html=True
        )

        display_df = df[["Document", "Slide Number", "Priority"]]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        high_df = df[df["Priority"] == "High Priority"]

        if not high_df.empty:
            csv = high_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download Important Slides",
                data=csv,
                file_name="important_slides.csv",
                mime="text/csv"
            )

        st.markdown(
            '<div class="section-title">AI Study Tools</div>',
            unsafe_allow_html=True
        )

        tool1, tool2 = st.columns(2)

        with tool1:
            st.markdown("""
            <div class="tool-card">
                <h3>📖 Slide Explainer</h3>
                <p>Understand difficult lecture slides in Easy English or Roman Urdu.</p>
            </div>
            """, unsafe_allow_html=True)

        with tool2:
            st.markdown("""
            <div class="tool-card">
                <h3>💬 Ask AI</h3>
                <p>Ask questions and get answers based on your uploaded lecture.</p>
            </div>
            """, unsafe_allow_html=True)

        tool3, tool4 = st.columns(2)

        with tool3:
            st.markdown("""
            <div class="tool-card">
                <h3>📝 Smart Notes</h3>
                <p>Generate detailed exam notes and quick revision material.</p>
            </div>
            """, unsafe_allow_html=True)

        with tool4:
            st.markdown("""
            <div class="tool-card">
                <h3>🎯 Practice Quiz</h3>
                <p>Test your knowledge with five AI-generated MCQs.</p>
            </div>
            """, unsafe_allow_html=True)

        documents = df["Document"].unique().tolist()

        selected_document = st.selectbox(
            "Select a lecture for AI study tools",
            documents
        )

        selected_df = df[df["Document"] == selected_document]

        lecture_context = "\n\n".join(
            [
                f"Slide {row['Slide Number']}:\n{row['Slide Text']}"
                for _, row in selected_df.iterrows()
                if row["Slide Text"].strip()
            ]
        )

        st.session_state.selected_document = selected_document
        st.session_state.lecture_context = lecture_context

    elif df is not None:
        st.warning("No readable slide text was found in the uploaded PDFs.")


# SLIDE EXPLAINER
elif page == "Slide Explainer":

    st.markdown(
        '<div class="section-title">📖 Slide Explainer</div>',
        unsafe_allow_html=True
    )

    st.write("Understand any difficult slide in simple language.")

    df = st.session_state.lecture_df

    if df is None or df.empty:
        st.info("First upload and analyze your lecture from the Dashboard.")

    else:
        documents = df["Document"].unique().tolist()

        selected_document = st.selectbox(
            "Select Lecture",
            documents,
            key="explain_document"
        )

        selected_df = df[df["Document"] == selected_document]

        slide_numbers = selected_df["Slide Number"].tolist()

        selected_slide = st.selectbox(
            "Select Slide Number",
            slide_numbers
        )

        slide_row = selected_df[
            selected_df["Slide Number"] == selected_slide
        ].iloc[0]

        st.markdown("### Original Slide Content")

        st.text_area(
            "Slide Text",
            slide_row["Slide Text"],
            height=180,
            disabled=True
        )

        language = st.radio(
            "Explanation Language",
            ["Easy English", "Roman Urdu"],
            horizontal=True
        )

        if st.button("Explain This Slide", use_container_width=True):

            if not slide_row["Slide Text"].strip():
                st.warning("This slide does not contain readable text.")

            else:
                prompt = f"""
Explain this lecture slide in {language}.

Requirements:
- Explain every important concept.
- Use simple student-friendly language.
- Explain definitions and formulas step by step.
- Give examples where useful.
- Do not skip important information.
- Preserve technical English terms in Roman Urdu.
- Use headings and bullet points.
- Use only the provided slide content.

Slide:
{slide_row['Slide Text']}
"""

                with st.spinner("Preparing your explanation..."):
                    answer = generate_ai_response(
                        prompt,
                        max_tokens=3000
                    )

                st.markdown("### Explanation")
                st.markdown(answer)


# ASK AI
elif page == "Ask AI":

    st.markdown(
        '<div class="section-title">💬 Ask AI About Your Lecture</div>',
        unsafe_allow_html=True
    )

    st.write("Ask questions and get answers using your uploaded lecture content.")

    df = st.session_state.lecture_df

    if df is None or df.empty:
        st.info("First upload and analyze your lecture from the Dashboard.")

    else:
        documents = df["Document"].unique().tolist()

        selected_document = st.selectbox(
            "Select Lecture",
            documents,
            key="ask_document"
        )

        selected_df = df[df["Document"] == selected_document]

        lecture_context = "\n\n".join(
            [
                f"Slide {row['Slide Number']}:\n{row['Slide Text']}"
                for _, row in selected_df.iterrows()
                if row["Slide Text"].strip()
            ]
        )

        question = st.text_area(
            "Write your question",
            placeholder="Example: Explain the difference between verification and validation.",
            height=110
        )

        if st.button("Ask Lecture Lens", use_container_width=True):

            if not question.strip():
                st.warning("Please enter your question.")

            elif not lecture_context.strip():
                st.warning("No readable lecture text is available.")

            else:
                prompt = f"""
Answer the student's question using only this lecture content.

Question:
{question}

Lecture:
{lecture_context[:20000]}

Instructions:
- Give a detailed but easy-to-understand answer.
- Use headings and examples if available in the lecture.
- Do not invent information.
- If the answer is not present, clearly say so.
"""

                with st.spinner("Finding your answer..."):
                    answer = generate_ai_response(
                        prompt,
                        max_tokens=3000
                    )

                st.markdown("### AI Answer")
                st.markdown(answer)


# SMART NOTES
elif page == "Smart Notes":

    st.markdown(
        '<div class="section-title">📝 Smart Lecture Notes</div>',
        unsafe_allow_html=True
    )

    st.write("Create detailed exam-oriented notes from your lecture.")

    df = st.session_state.lecture_df

    if df is None or df.empty:
        st.info("First upload and analyze your lecture from the Dashboard.")

    else:
        documents = df["Document"].unique().tolist()

        selected_document = st.selectbox(
            "Select Lecture",
            documents,
            key="notes_document"
        )

        selected_df = df[df["Document"] == selected_document]

        lecture_context = "\n\n".join(
            [
                f"Slide {row['Slide Number']}:\n{row['Slide Text']}"
                for _, row in selected_df.iterrows()
                if row["Slide Text"].strip()
            ]
        )

        note_format = st.selectbox(
            "Choose Notes Format",
            [
                "Detailed Exam Notes",
                "Easy English Notes",
                "Roman Urdu Notes",
                "Quick Revision Notes"
            ]
        )

        if st.button("Generate Study Notes", use_container_width=True):

            if not lecture_context.strip():
                st.warning("No readable lecture text is available.")

            else:
                prompt = f"""
Create {note_format} from the lecture content.

Requirements:
- Cover all important lecture topics.
- Do not make the notes too short.
- Include definitions and explanations.
- Include formulas and explain their symbols.
- Include important examples.
- Use clear headings and subheadings.
- Do not skip important concepts.
- Do not add information outside the lecture.
- For Roman Urdu, explain in easy Roman Urdu but preserve technical English terms.
- For Quick Revision Notes, keep the content concise but cover all major concepts.

Lecture:
{lecture_context[:20000]}
"""

                with st.spinner("Generating your study notes..."):
                    notes = generate_ai_response(
                        prompt,
                        max_tokens=6000
                    )

                st.session_state.summary_text = notes

        if st.session_state.summary_text:

            st.markdown("### Your Study Notes")
            st.markdown(st.session_state.summary_text)

            st.download_button(
                "⬇️ Download Study Notes",
                data=st.session_state.summary_text,
                file_name="Lecture_Lens_Study_Notes.txt",
                mime="text/plain"
            )


# PRACTICE QUIZ
elif page == "Practice Quiz":

    st.markdown(
        '<div class="section-title">🎯 Practice Quiz</div>',
        unsafe_allow_html=True
    )

    st.write("Generate five MCQs from your lecture and test your preparation.")

    df = st.session_state.lecture_df

    if df is None or df.empty:
        st.info("First upload and analyze your lecture from the Dashboard.")

    else:
        documents = df["Document"].unique().tolist()

        selected_document = st.selectbox(
            "Select Lecture",
            documents,
            key="quiz_document"
        )

        selected_df = df[df["Document"] == selected_document]

        lecture_context = "\n\n".join(
            [
                f"Slide {row['Slide Number']}:\n{row['Slide Text']}"
                for _, row in selected_df.iterrows()
                if row["Slide Text"].strip()
            ]
        )

        if st.button("Generate 5 MCQs", use_container_width=True):

            if not lecture_context.strip():
                st.warning("No readable lecture text is available.")

            else:
                with st.spinner("Creating your quiz..."):
                    questions = generate_quiz(lecture_context)

                if questions:
                    st.session_state.quiz_data = questions
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False
                    st.success("Your quiz is ready!")

                else:
                    st.error("Quiz could not be generated. Please try again.")

        questions = st.session_state.quiz_data

        if questions:

            st.markdown("### Answer the Questions")

            if not st.session_state.quiz_submitted:

                for index, question in enumerate(questions):

                    st.markdown(
                        f"**Q{index + 1}. {question['question']}**"
                    )

                    selected_answer = st.radio(
                        f"Choose your answer for question {index + 1}",
                        question["options"],
                        key=f"quiz_question_{index}",
                        index=None
                    )

                    if selected_answer:
                        st.session_state.quiz_answers[index] = selected_answer

                    st.divider()

                if st.button("Submit Quiz", use_container_width=True):

                    if len(st.session_state.quiz_answers) != 5:
                        st.warning("Please answer all five questions first.")

                    else:
                        st.session_state.quiz_submitted = True
                        st.rerun()

            else:

                score = 0

                for index, question in enumerate(questions):

                    user_answer = st.session_state.quiz_answers.get(index)
                    correct_answer = question["correct_answer"]

                    st.markdown(
                        f"**Q{index + 1}. {question['question']}**"
                    )

                    if user_answer == correct_answer:
                        score += 1
                        st.success(f"Correct! Your answer: {user_answer}")

                    else:
                        st.error(f"Your answer: {user_answer}")

                    st.info(f"Correct Answer: {correct_answer}")
                    st.write(f"Explanation: {question['explanation']}")
                    st.divider()

                st.markdown("### Your Quiz Result")
                st.metric("Your Score", f"{score}/5")

                if score == 5:
                    st.success("Excellent! All answers are correct.")

                elif score >= 3:
                    st.success("Good work! Keep practicing.")

                else:
                    st.info("Keep studying your lecture and try again.")

                if st.button("Try Again", use_container_width=True):
                    reset_quiz()
                    st.rerun()


# Footer
st.markdown("""
<div class="footer">
    LECTURE LENS · BILINGUAL AI STUDY COMPANION
</div>
""", unsafe_allow_html=True)
