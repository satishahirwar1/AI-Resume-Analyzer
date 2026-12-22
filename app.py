import streamlit as st
import re
import pytesseract
import pypdfium2 as pdfium
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

import streamlit as st
from pypdf import PdfReader
from docx import Document

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import re


# Page Configuration
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# Application Title
st.title("📄 AI Resume Analyzer")

st.write(
    "Upload your resume and compare it "
    "with a job description."
)

st.divider()


# Skills Database
SKILLS = [
    "python",
    "java",
    "c++",
    "sql",
    "html",
    "css",
    "javascript",
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "data science",
    "data analysis",
    "excel",
    "power bi",
    "tableau",
    "pandas",
    "numpy",
    "tensorflow",
    "django",
    "flask",
    "react",
    "git",
    "github",
    "cloud computing",
    "communication",
    "problem solving"
]


# Extract PDF Text
def extract_pdf(file):

    # Step 1: Read PDF
    reader = PdfReader(file)

    text = ""

    # Step 2: Extract normal PDF text
    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    # Step 3: Check if text was found
    if len(text.strip()) > 30:
        return text

    # Step 4: Use OCR for scanned PDFs
    pdf = pdfium.PdfDocument(file.getvalue())

    ocr_text = ""

    for page_number in range(len(pdf)):

        page = pdf[page_number]

        image = page.render(scale=2).to_pil()

        page_text = pytesseract.image_to_string(
            image,
            lang="eng"
        )

        ocr_text += page_text + "\n"

    return ocr_text

# Extract DOCX Text
def extract_docx(file):

    document = Document(file)

    text = ""

    for paragraph in document.paragraphs:

        text += paragraph.text + "\n"

    return text


# Extract Skills
def extract_skills(text):

    text = text.lower()

    found_skills = []

    for skill in SKILLS:

        pattern = (
            r"(?<![a-z0-9+#.])"
            + re.escape(skill)
            + r"(?![a-z0-9+#.])"
        )

        if re.search(pattern, text):

            found_skills.append(skill)

    return found_skills


# Calculate Resume Score
def calculate_similarity(resume, job):

    documents = [resume, job]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )[0][0]

    return round(similarity * 100, 2)


# Generate Suggestions
def generate_suggestions(resume_skills, job_skills):

    missing_skills = []

    for skill in job_skills:

        if skill not in resume_skills:

            missing_skills.append(skill)

    suggestions = []

    if missing_skills:

        suggestions.append(
            "Learn missing skills: "
            + ", ".join(missing_skills)
        )

    suggestions.append(
        "Add relevant projects to your resume."
    )

    suggestions.append(
        "Include your technical skills clearly."
    )

    suggestions.append(
        "Add measurable achievements."
    )

    return missing_skills, suggestions


# Upload Resume
st.header("1. Upload Resume")

uploaded_file = st.file_uploader(
    "Upload PDF or DOCX",
    type=["pdf", "docx"]
)


# Job Description
st.header("2. Job Description")

job_description = st.text_area(
    "Paste job description here",
    height=200
)


# Analyze Button
if st.button("Analyze Resume"):

    if uploaded_file is None:

        st.error("Please upload your resume.")

    elif not job_description.strip():

        st.error("Please enter job description.")

    else:

        try:

            # Extract Resume Text

            if uploaded_file.name.lower().endswith(".pdf"):

                resume_text = extract_pdf(uploaded_file)

            else:

                resume_text = extract_docx(uploaded_file)


            if not resume_text.strip():

                st.error("No readable text found in resume.")

                st.stop()


            # Skill Extraction

            resume_skills = extract_skills(resume_text)

            job_skills = extract_skills(job_description)


            # Calculate Score

            score = calculate_similarity(
                resume_text,
                job_description
            )


            # Missing Skills

            missing_skills, suggestions = generate_suggestions(
                resume_skills,
                job_skills
            )


            # Display Results

            st.divider()

            st.header("3. Resume Analysis Report")

            st.metric(
                "Resume Match Score",
                f"{score}%"
            )

            st.progress(int(score))

            st.subheader("Skills Found")

            st.success(
                ", ".join(resume_skills)
                if resume_skills
                else "No skills found"
            )

            st.subheader("Missing Skills")

            st.warning(
                ", ".join(missing_skills)
                if missing_skills
                else "No missing skills detected"
            )

            st.subheader("Improvement Suggestions")

            for suggestion in suggestions:

                st.write("👉", suggestion)

            st.info(
                "This score is an automated text similarity "
                "estimate, not a hiring prediction."
            )


        except Exception as error:

            st.error(f"Error: {error}")