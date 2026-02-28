import os
import uuid
import httpx
from io import BytesIO
from datetime import datetime
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse, PlainTextResponse
from dotenv import load_dotenv
from PyPDF2 import PdfReader

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.enums import TA_LEFT

# ----------------------------
# CONFIG
# ----------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set in .env")

GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"gemini-2.5-flash:generateContent?key={API_KEY}"
)

app = FastAPI(title="Cover Letter Generator")

generated_letters = {}

# ----------------------------
# PDF TEXT EXTRACTION
# ----------------------------

def extract_pdf_text(file: UploadFile) -> str:
    reader = PdfReader(file.file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return " ".join(text.split())

# ----------------------------
# PROMPT BUILDER 
# ----------------------------

def build_prompt(
    resume_text: str,
    job_description: str,
    letter_type: str,
    current_date: str,
    recipient_name: str | None
):
    base_rules = """
GENERAL RULES:
- Follow structure EXACTLY.
- Do not skip header, salutation, or closing.
- Extract real name, phone, email, city from resume.
- Extract real company name from job description.
- Do not invent details.
- Maintain professional tone.
- DO NOT use markdown tables.
- DO NOT use pipe characters (|) for formatting.
- Return ONLY formatted letter text.
"""

    if letter_type == "standard":
        structure = f"""
FORMAT: STANDARD COVER LETTER
Header:
[Full Name]
[Phone] - [Email] - [City, State]
{current_date}
[Company Name]

Dear Hiring Manager,

Paragraph 1: Express excitement and alignment with role.
Paragraph 2: Relevant experience + measurable achievements.
Paragraph 3: Why strong fit + gratitude + call to action.

Complimentary close,
[Full Name]
"""

    elif letter_type == "prospecting":
        structure = f"""
FORMAT: PROSPECTING LETTER
Header:
[Full Name]
[Phone] - [Email] - [City, State]
{current_date}
[Company Name]

Dear Hiring Manager,

Paragraph 1: Introduce yourself and role type you're seeking.
Paragraph 2: Mention company research + achievements.
Paragraph 3: Propose value + request discussion.

Complimentary close,
[Full Name]
"""

    elif letter_type == "networking":
        recipient = recipient_name if recipient_name else "Hiring Manager"

        structure = f"""
FORMAT: NETWORKING LETTER
Header:
[Full Name]
[Phone] - [Email] - [City, State]
{current_date}
{recipient}
[Company Name]

Dear {recipient},

Paragraph 1: Reference connection or introduction.
Paragraph 2: Brief background + experiences.
Paragraph 3: Request advice/referral + gratitude.

Complimentary close,
[Full Name]
"""

    elif letter_type == "t-format":
        structure = f"""
FORMAT: T-FORMAT COVER LETTER

Header:
[First name] [Last name], [Degree or certification if applicable]
[Phone number] - [Email address] - [City], [State]
{current_date}
[Company name]

Dear Hiring Manager,

Opening paragraph expressing enthusiasm for role and company.

Create a T-Format section in plain text (NOT a table):
Write:

Your Requirements:
- Requirement 1 from job description
- Requirement 2
- Requirement 3

My Qualifications:
- Matching skill or achievement 1
- Matching skill or achievement 2
- Matching skill or achievement 3

Then explain strongest alignment in detail using measurable data.

Highlight why this makes you ideal candidate.

Express gratitude.

Restate interest and call to action.

Complimentary close,
[Full Name]
"""

    else:
        raise HTTPException(status_code=400, detail="Invalid letter type.")

    return f"""
You are a professional cover letter writer.
{base_rules}
{structure}

Resume Content:
{resume_text}

Job Description:
{job_description}
"""

# ----------------------------
# GEMINI CALL 
# ----------------------------

async def generate_letter_async(prompt: str):
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.6,
            "maxOutputTokens": 2500
        }
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(GEMINI_URL, json=payload, timeout=60.0)
        response.raise_for_status()
        result = response.json()
        return result["candidates"][0]["content"]["parts"][0]["text"]

# ----------------------------
# PDF GENERATOR 
# ----------------------------

def create_pdf_buffer(content: str) -> BytesIO:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, rightMargin=72, leftMargin=72,
                            topMargin=72, bottomMargin=72)

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        name='BodyStyle',
        parent=styles['Normal'],
        fontSize=11,
        leading=14,
        spaceAfter=10,
        alignment=TA_LEFT
    )

    elements = []
    for line in content.split("\n"):
        if not line.strip():
            elements.append(Spacer(1, 0.12 * inch))
        else:
            elements.append(Paragraph(line.strip(), body_style))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# ----------------------------
# GENERATE
# ----------------------------

@app.post("/generate-cover-letter")
async def generate_cover_letter(
    resume_pdf: UploadFile = File(...),
    job_description: str = Form(...),
    letter_type: str = Form("standard"),
    recipient_name: str = Form(None)
):

    if not resume_pdf.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    current_date = datetime.now().strftime("%B %d, %Y")

    resume_text = extract_pdf_text(resume_pdf)

    prompt = build_prompt(
        resume_text,
        job_description,
        letter_type,
        current_date,
        recipient_name
    )

    letter_text = await generate_letter_async(prompt)

    letter_id = str(uuid.uuid4())
    generated_letters[letter_id] = letter_text

    return {
        "letter_id": letter_id,
        "preview": letter_text
    }


@app.get("/download-cover-letter/{letter_id}")
def download_cover_letter(letter_id: str):

    if letter_id not in generated_letters:
        raise HTTPException(status_code=404, detail="Letter not found.")

    letter_text = generated_letters[letter_id]

    pdf_file = create_pdf_buffer(letter_text)

    filename = f"Cover_Letter_{letter_id[:6]}.pdf"

    return StreamingResponse(
        pdf_file,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.get("/health")
async def health():
    return {"status": "healthy"}
