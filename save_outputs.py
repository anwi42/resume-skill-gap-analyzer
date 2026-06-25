from extractors import extract_text_from_pdf, extract_text_from_docx, extract_skills, extract_required_skills

# Extract resume skills once
pdf_result = extract_text_from_pdf("test_files/RESUME-ANWI SINHA.pdf")
resume_skills = extract_skills(pdf_result)

with open("test_files/saved_resume_skills.txt", "w", encoding="utf-8") as f:
    f.write(resume_skills)

# Extract JD skills once
jd_result = extract_text_from_docx("test_files/ml_jd.docx")
jd_skills = extract_required_skills(jd_result)

with open("test_files/saved_jd_skills.txt", "w", encoding="utf-8") as f:
    f.write(jd_skills)

print("Saved both skill lists to text files.")