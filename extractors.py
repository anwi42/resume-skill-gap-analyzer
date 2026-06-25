import fitz
from docx import Document
from groq import Groq
from dotenv import load_dotenv
import os
import time

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=groq_api_key)


def call_gemini_with_retry(model_name, prompt, max_retries=3, delay=15):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Groq call failed (attempt {attempt+1}): {e}")
                print(f"Retrying in {delay} seconds...")
                time.sleep(delay)
            else:
                raise


def extract_text_from_pdf(file_path):
    text = ""
    doc = fitz.open(file_path)
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def extract_text_from_docx(file_path):
    doc = Document(file_path)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text += cell.text + "\n"
    return text


def extract_skills(resume_text):
    prompt = f"""
You are analyzing a resume. Extract ONLY the professional skills mentioned in the text below.

Include technical skills, tools, software, programming languages, soft skills, and domain-specific
professional skills (e.g. for any field: medicine, journalism, business, design, engineering, etc).

STRICT RULES:
- Do NOT include name, age, address, phone number, email, date of birth, father's name,
  hobbies/interests, language proficiency (English/Hindi/etc), or education institution names/degrees.
- Each skill must be a short, clean phrase (2-4 words max). No extra notes besides the tag below.
- Do NOT combine multiple skills into one phrase.
- Remove duplicate skills.
- After EVERY skill, add a tag: [technical] if it's a tool, technology, language, software, or
  hard/measurable skill. Add [soft] if it's a communication, teamwork, attitude, or interpersonal skill.

Format each item EXACTLY like this: SkillName [technical]  or  SkillName [soft]

Return ONLY a comma-separated list in that format, nothing else. No explanations, no headers.

Resume text:
{resume_text}
"""
    return call_gemini_with_retry("llama-3.3-70b-versatile", prompt)


def extract_required_skills(jd_text):
    prompt = f"""
You are analyzing a job description. Extract ONLY the skills, tools, and technologies
REQUIRED or PREFERRED for this role.

Include technical skills, tools, software, programming languages, soft skills, and domain-specific
professional skills (applicable to any field: medicine, journalism, business, design, engineering, etc).

STRICT RULES:
- Do NOT include educational qualifications or degrees (e.g. B.Tech, BCA, MBA, B.Sc, M.Sc).
- Do NOT include company name, location, salary, benefits, or application instructions.
- Do NOT include certifications/projects mentions as their own item - extract the underlying skill itself.
- Each skill must be a short, clean phrase (2-4 words max). No extra notes besides the tag below.
- Do NOT combine multiple skills into one phrase.
- Remove duplicate skills.
- After EVERY skill, add a tag: [technical] if it's a tool, technology, language, software, or
  hard/measurable skill. Add [soft] if it's a communication, teamwork, attitude, or interpersonal skill.

Format each item EXACTLY like this: SkillName [technical]  or  SkillName [soft]

Return ONLY a comma-separated list in that format, nothing else. No explanations, no headers.

Job description text:
{jd_text}
"""
    return call_gemini_with_retry("llama-3.3-70b-versatile", prompt)