from fastapi import FastAPI, UploadFile, File
import shutil
import os

from extractors import extract_text_from_pdf, extract_text_from_docx, extract_skills, extract_required_skills
from comparator import compare_skills, parse_skill_string, refine_gaps_with_ai, final_result
from fastapi.responses import FileResponse

app = FastAPI()


def save_upload(file: UploadFile, destination_folder="temp_uploads"):
    os.makedirs(destination_folder, exist_ok=True)
    file_path = os.path.join(destination_folder, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return file_path


def extract_text_by_type(file_path):
    if file_path.lower().endswith(".pdf"):
        return extract_text_from_pdf(file_path)
    elif file_path.lower().endswith(".docx"):
        return extract_text_from_docx(file_path)
    else:
        raise ValueError("Unsupported file type. Please upload PDF or DOCX.")


@app.get("/")
def read_root():
    return FileResponse("index.html")


@app.post("/analyze")
async def analyze(resume: UploadFile = File(...), jd: UploadFile = File(...)):
    resume_path = save_upload(resume)
    jd_path = save_upload(jd)

    resume_text = extract_text_by_type(resume_path)
    jd_text = extract_text_by_type(jd_path)

    resume_skills_str = extract_skills(resume_text)
    jd_skills_str = extract_required_skills(jd_text)

    comparison = compare_skills(resume_skills_str, jd_skills_str)

    resume_skills_list = parse_skill_string(resume_skills_str)
    refinement_text = refine_gaps_with_ai(resume_skills_list, comparison["gaps"])

    result = final_result(comparison["matched"], comparison["gaps"], refinement_text)

    os.remove(resume_path)
    os.remove(jd_path)

    return result