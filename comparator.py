import re
from difflib import SequenceMatcher
from extractors import call_gemini_with_retry


def parse_skill_string(skill_string):
    # Parses "Python [technical], Communication [soft]" into
    # [{"name": "python", "type": "technical"}, {"name": "communication", "type": "soft"}]
    raw_list = skill_string.split(",")
    parsed = []

    for item in raw_list:
        item = item.strip()
        if not item:
            continue

        match = re.search(r"\[(technical|soft)\]", item, re.IGNORECASE)
        skill_type = match.group(1).lower() if match else "technical"  # default if tag missing

        name = re.sub(r"\[(technical|soft)\]", "", item, flags=re.IGNORECASE).strip()
        name = name.strip(" .-").lower()

        if name and len(name) > 1:
            parsed.append({"name": name, "type": skill_type})

    # remove duplicate names, keep first occurrence
    seen = set()
    deduped = []
    for s in parsed:
        if s["name"] not in seen:
            seen.add(s["name"])
            deduped.append(s)

    return deduped


def deduplicate_similar(skill_dicts, threshold=0.75):
    deduped = []
    for skill in skill_dicts:
        is_duplicate = False
        for existing in deduped:
            similarity = SequenceMatcher(None, skill["name"], existing["name"]).ratio()
            if similarity >= threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            deduped.append(skill)
    return deduped


def compare_skills(resume_skills_str, jd_skills_str):
    resume_list = parse_skill_string(resume_skills_str)
    jd_list = parse_skill_string(jd_skills_str)

    resume_names = [s["name"] for s in resume_list]

    matched = []
    gaps = []

    for jd_skill in jd_list:
        found = any(
            jd_skill["name"] == rname or jd_skill["name"] in rname or rname in jd_skill["name"]
            for rname in resume_names
        )
        if found:
            matched.append(jd_skill)
        else:
            gaps.append(jd_skill)

    return {
        "matched": matched,
        "gaps": gaps
    }


def refine_gaps_with_ai(resume_skills_list, gaps_list):
    resume_text = ", ".join(s["name"] for s in resume_skills_list)
    gaps_text = ", ".join(s["name"] for s in gaps_list)

    prompt = f"""
A candidate has these skills: {resume_text}

A job requires these skills, which were marked as gaps: {gaps_text}

For each gap skill, decide if the candidate's existing skills ACTUALLY demonstrate that specific
skill or tool. Be STRICT:
- A skill is "covered" only if the candidate has that EXACT tool/skill, or a direct, undeniable
  equivalent (e.g. "JS" = "JavaScript").
- Generic skills like Python, SQL, or Machine Learning do NOT automatically cover specific tools
  like Power BI, Tableau, ETL, Pivot Tables, or Excel Dashboards.
- Soft skills should remain in STILL_GAPS unless the resume explicitly demonstrates them.
- When in doubt, keep it in STILL_GAPS. Do not guess generously.

Return ONLY two comma-separated lists in EXACTLY this format, nothing else:

STILL_GAPS: skill1, skill2, skill3
ALREADY_COVERED: skillA, skillB
"""
    return call_gemini_with_retry("llama-3.3-70b-versatile", prompt)


def parse_ai_refinement(refinement_text, gaps_list):
    # gaps_list has the original {"name":..., "type":...} dicts so we can recover the type
    type_lookup = {s["name"]: s["type"] for s in gaps_list}

    still_gaps_names = []
    covered_names = []

    for line in refinement_text.split("\n"):
        line = line.strip()
        if line.startswith("STILL_GAPS:"):
            content = line.replace("STILL_GAPS:", "").strip()
            still_gaps_names = [s.strip().lower() for s in content.split(",") if s.strip()]
        elif line.startswith("ALREADY_COVERED:"):
            content = line.replace("ALREADY_COVERED:", "").strip()
            covered_names = [s.strip().lower() for s in content.split(",") if s.strip()]

    still_gaps = [{"name": n, "type": type_lookup.get(n, "technical")} for n in still_gaps_names]
    already_covered = [{"name": n, "type": type_lookup.get(n, "technical")} for n in covered_names]

    return still_gaps, already_covered


def generate_recommendations(resume_skills_list, final_gaps):
    if not final_gaps:
        return {}

    resume_text = ", ".join(resume_skills_list)
    gaps_text = ", ".join(final_gaps)

    prompt = f"""
A candidate has these skills: {resume_text}

They are missing these skills for a job they want: {gaps_text}

For EACH missing skill, give one short, specific, actionable suggestion (max 15 words) on how
they could realistically close that gap — could be a course, a project idea, a certification,
or pointing out if something closely related already exists in their skills but wasn't worded
clearly enough to count as a match.

Return ONLY in this exact format, one line per skill, nothing else:
SkillName: suggestion text
"""
    response_text = call_gemini_with_retry("llama-3.3-70b-versatile", prompt)

    recommendations = {}
    for line in response_text.split("\n"):
        line = line.strip()
        if ":" in line:
            skill, suggestion = line.split(":", 1)
            recommendations[skill.strip().lower()] = suggestion.strip()

    return recommendations


def final_result(python_matched, python_gaps, ai_refinement_text):
    still_gaps, already_covered = parse_ai_refinement(ai_refinement_text, python_gaps)

    final_matched = python_matched + already_covered
    final_gaps = still_gaps

    final_matched = deduplicate_similar(final_matched)
    final_gaps = deduplicate_similar(final_gaps)

    def weight(skill):
        return 0.5 if skill["type"] == "soft" else 2

    matched_weight = sum(weight(s) for s in final_matched)
    total_weight = matched_weight + sum(weight(s) for s in final_gaps)

    score = round((matched_weight / total_weight) * 100, 1) if total_weight else 0

    matched_names = [s["name"] for s in final_matched]
    gap_names = [s["name"] for s in final_gaps]

    recommendations = generate_recommendations(matched_names, gap_names)

    return {
        "matched": matched_names,
        "gaps": gap_names,
        "score": score,
        "recommendations": recommendations
    }