# Lecture Lens
### Your Bilingual, Syllabus-Bound AI Study Companion

## 1. Project Overview

Lecture Lens is an AI-powered study companion designed to help university students understand lecture slides and prepare for exams. It analyzes uploaded lecture PDFs and provides explanations, summaries, notes, and practice questions in English and Roman Urdu.

## 2. Key Features

- Dashboard
- Slide Explainer
- Ask AI
- Smart Notes
- Practice Quiz
- English and Roman Urdu support
- Machine Learning-based slide priority classification

## 3. Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Decision Tree Classifier
- Groq API
- PyPDF
- Joblib

## 4. Machine Learning Approach

Lecture Lens uses TF-IDF Vectorization and a Decision Tree Classifier to classify lecture slides into High Priority and Normal Priority.

The training dataset contains 134 labeled slides.

### Evaluation Results

- Cross-validation Macro F1-score: approximately 0.70
- Held-out Test Accuracy: approximately 59.26%
- Held-out Test Macro F1-score: approximately 0.59

## 5. Installation and Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/misbahnawaz2004-code/LectureLens.git
```

### Step 2: Open Project Folder

```bash
cd LectureLens
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Environment (Windows)

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Configure API Key

Create a `.env` file and add your own Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key to GitHub.

### Step 7: Run Application

```bash
python -m streamlit run app.py
```

## 6. Live Application

[Open Lecture Lens](https://lecturelens-nln8ed5aypqdrxt4sbptmb.streamlit.app/)

## 7. GitHub Repository

[View Source Code](https://github.com/misbahnawaz2004-code/LectureLens)

## 8. Responsible AI

AI-generated content may contain inaccuracies. Students should verify important information using their original lecture materials. Lecture Lens is a study-support tool and does not replace teachers or course materials.

## 9. Project Purpose

Lecture Lens aims to make lecture preparation easier, improve understanding of academic concepts, and support effective exam revision through AI-assisted learning.
## 10. Project Track and Team

**Project Track:** Track B – Product Development

**Team Members:**
1. Misbah Nawaz
2. Hafsa Noureen

## 11. Limitations

- Scanned PDFs may not work properly because OCR support is not currently implemented.
- AI-generated answers may sometimes contain incorrect or incomplete information.
- The application processes a limited portion of the extracted lecture text.
- Slide priority classification may produce incorrect predictions.

## 12. AI-Use Statement

OpenAI ChatGPT was used for assistance with code debugging, understanding technical errors, and documentation drafting. Groq API is used for AI-powered content generation within the application.

The team reviewed and tested the implemented features and remains responsible for the submitted work.
