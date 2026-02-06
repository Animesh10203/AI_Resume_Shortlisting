# -------- IMPORTS --------
import os
import PyPDF2
import docx
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------- CLEAN TEXT FUNCTION --------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text


# -------- FUNCTION TO READ PDF --------
def read_pdf(file_path):
    text = ""
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text


# -------- FUNCTION TO READ DOCX --------
def read_docx(file_path):
    doc = docx.Document(file_path)
    text = ""
    for para in doc.paragraphs:
        text += para.text + " "
    return text


# -------- FUNCTION TO READ JOB DESCRIPTION --------
def read_job_description(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()
    return clean_text(text)


# -------- READ JOB DESCRIPTION --------
job_description = read_job_description("job_description.txt")

print("\n====================")
print("JOB DESCRIPTION:")
print(job_description[:300])


# -------- READ ALL RESUMES --------
resume_folder = "resumes"
resume_texts = {}
resume_names = []

for file in os.listdir(resume_folder):
    path = os.path.join(resume_folder, file)

    if file.endswith(".pdf"):
        text = clean_text(read_pdf(path))
        resume_texts[file] = text
        resume_names.append(file)

    elif file.endswith(".docx"):
        text = clean_text(read_docx(path))
        resume_texts[file] = text
        resume_names.append(file)

#Animesh meri rand
#udbhav meri randi
# -------- AI MATCHING --------
documents = [job_description] + list(resume_texts.values())

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# Compare JD with each resume
similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])


# -------- DISPLAY RESULTS --------
print("\n====================")
print("RESUME MATCH SCORES:\n")

results = []

for i, score in enumerate(similarity_scores[0]):
    percentage = round(score * 100, 2)
    results.append((resume_names[i], percentage))

# Sort by score
results.sort(key=lambda x: x[1], reverse=True)

for name, score in results:
    status = "Shortlisted" if score >= 50 else "Rejected"
    print(f"{name} --> {score}% --> {status}")
