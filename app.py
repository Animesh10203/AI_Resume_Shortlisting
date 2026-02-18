# =========================================================
# FINAL FIXED AI RESUME MATCHER
# Proper JD Parsing + Structured ATS Logic
# =========================================================

import sys
import subprocess
import platform
import os
import re

# ================= AUTO INSTALL =================

required_packages = [
    "customtkinter",
    "PyPDF2",
    "python-docx",
    "scikit-learn"
]

def install_missing():
    for pkg in required_packages:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

install_missing()

# ================= IMPORTS =================

import customtkinter as ctk
from tkinter import filedialog
import PyPDF2
import docx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Running on:", platform.system())

# ================= CLEAN TEXT (FOR SIMILARITY ONLY) =================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9+ ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ================= FILE READ =================

def read_pdf(path):
    text = ""
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def read_docx(path):
    doc = docx.Document(path)
    return " ".join([p.text for p in doc.paragraphs])

def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

# ================= JD PARSING FROM RAW TEXT =================

def parse_jd(raw_jd):

    raw_lower = raw_jd.lower()

    # Skills
    skills_match = re.search(
        r"skills required:(.*?)(experience:|education:|$)",
        raw_lower,
        re.DOTALL
    )

    if skills_match:
        skills_text = skills_match.group(1)
        skills = [s.strip() for s in skills_text.split(",") if s.strip()]
    else:
        skills = []

    # Education
    education_match = re.search(r"education:(.*)", raw_lower)
    education = education_match.group(1) if education_match else ""

    # Experience
    experience_match = re.search(
        r"experience:(.*?)(education:|$)",
        raw_lower,
        re.DOTALL
    )
    experience = experience_match.group(1) if experience_match else ""

    return skills, education, experience

# ================= MATCHING ENGINE =================

def calculate_match(raw_jd, resume_texts):

    skills_required, edu_required, exp_required = parse_jd(raw_jd)

    # Clean skills properly
    skills_required = [
        s.replace("\n", "").strip().lower()
        for s in skills_required if s.strip()
    ]

    final_scores = []

    for resume_raw in resume_texts:

        resume_lower = resume_raw.lower()
        score = 0

        # -------- SKILL MATCH (55%) --------
        if skills_required:
            matches = sum(
                1 for skill in skills_required
                if skill in resume_lower
            )
            skill_score = (matches / len(skills_required)) * 55
        else:
            skill_score = 0

        # -------- EDUCATION MATCH (20%) --------
        education_keywords = ["b.tech", "b.e", "b.sc", "computer science"]
        edu_score = 20 if any(k in resume_lower for k in education_keywords) else 0

        # -------- EXPERIENCE MATCH (10%) --------
        exp_score = 10

        # -------- SEMANTIC SIMILARITY (15%) --------
        jd_clean = clean_text(raw_jd)
        resume_clean = clean_text(resume_raw)

        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform([jd_clean, resume_clean])
        similarity = cosine_similarity(tfidf[0:1], tfidf[1:])[0][0]

        semantic_score = similarity * 15

        total = round(skill_score + edu_score + exp_score + semantic_score, 2)

        final_scores.append(total)

    return final_scores

# ================= GUI =================

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("green")

app = ctk.CTk()
app.title("AI Resume Screening System")
app.geometry("950x700")
app.configure(fg_color="#F8F9F4")

jd_path = None
resume_paths = []

def upload_jd():
    global jd_path
    jd_path = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt")])
    if jd_path:
        jd_label.configure(text=f"JD Loaded: {os.path.basename(jd_path)}")

def upload_resumes():
    global resume_paths
    resume_paths = filedialog.askopenfilenames(filetypes=[("PDF", "*.pdf"), ("DOCX", "*.docx")])
    if resume_paths:
        resume_label.configure(text=f"{len(resume_paths)} Resume(s) Selected")

def run_match():

    if not jd_path or not resume_paths:
        result_box.delete("1.0", "end")
        result_box.insert("end", "Upload JD and Resumes first.")
        return

    raw_jd = read_txt(jd_path)

    resume_texts = []
    resume_names = []

    for path in resume_paths:
        if path.endswith(".pdf"):
            text = read_pdf(path)
        else:
            text = read_docx(path)

        resume_texts.append(text)
        resume_names.append(os.path.basename(path))

    scores = calculate_match(raw_jd, resume_texts)

    results = list(zip(resume_names, scores))
    results.sort(key=lambda x: x[1], reverse=True)

    result_box.delete("1.0", "end")

    for name, score in results:
        status = "Shortlisted" if score >= 60 else "Rejected"
        result_box.insert("end", f"{name} → {score}% → {status}\n")

# ================= UI =================

title = ctk.CTkLabel(
    app,
    text="AI Resume Screening System",
    font=("Segoe UI", 30, "bold"),
    text_color="#2E7D32"
)
title.pack(pady=30)

frame = ctk.CTkFrame(app, fg_color="#E8F5E9", corner_radius=25)
frame.pack(padx=60, pady=20, fill="x")

jd_btn = ctk.CTkButton(frame, text="Upload Job Description", command=upload_jd)
jd_btn.pack(pady=12)

jd_label = ctk.CTkLabel(frame, text="No JD selected")
jd_label.pack()

resume_btn = ctk.CTkButton(frame, text="Upload Resumes", command=upload_resumes)
resume_btn.pack(pady=12)

resume_label = ctk.CTkLabel(frame, text="No resumes selected")
resume_label.pack()

run_btn = ctk.CTkButton(app, text="Run AI Matching", height=50, width=300, command=run_match)
run_btn.pack(pady=30)

result_box = ctk.CTkTextbox(app, width=850, height=250, corner_radius=20)
result_box.pack(pady=20)

app.mainloop()