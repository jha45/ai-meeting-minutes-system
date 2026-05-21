import os
import uuid
import re
import json
from datetime import datetime
from functools import wraps
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, session, send_file
from flask_sqlalchemy import SQLAlchemy
import whisper
from transformers import T5ForConditionalGeneration, T5Tokenizer
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

# ─── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-in-production-please")
app.config["SESSION_COOKIE_NAME"] = "autominutes_v3"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///minutes.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

UPLOAD_FOLDER = Path("uploads")
OUTPUT_FOLDER = Path("output")
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"mp3", "wav", "m4a", "mp4", "webm", "ogg", "flac"}

# ─── Database Model ───────────────────────────────────────────────────────────
class Meeting(db.Model):
    id           = db.Column(db.Integer, primary_key=True)
    title        = db.Column(db.String(200))
    organization = db.Column(db.String(200))
    department   = db.Column(db.String(200))
    date         = db.Column(db.String(50))
    duration     = db.Column(db.String(20))
    transcript   = db.Column(db.Text)
    decisions    = db.Column(db.Text)
    actions      = db.Column(db.Text)
    points       = db.Column(db.Text)
    docx_path    = db.Column(db.String(500))
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)

    @property
    def dec_list(self):
        try:
            return json.loads(self.decisions or "[]")
        except Exception:
            return []

    @property
    def act_list(self):
        try:
            return json.loads(self.actions or "[]")
        except Exception:
            return []

    @property
    def pts_list(self):
        try:
            return json.loads(self.points or "[]")
        except Exception:
            return []

    @property
    def dec_count(self):
        return len(self.dec_list)

    @property
    def act_count(self):
        return len(self.act_list)

    @property
    def pts_count(self):
        return len(self.pts_list)


# ─── Auth ─────────────────────────────────────────────────────────────────────
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "minutes2026")

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ─── Model loading ─────────────────────────────────────────────────────────────
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")

print("Loading T5 model...")
T5_MODEL_PATH = Path("t5_meeting_model")
if T5_MODEL_PATH.exists():
    t5_tokenizer = T5Tokenizer.from_pretrained(str(T5_MODEL_PATH))
    t5_model     = T5ForConditionalGeneration.from_pretrained(str(T5_MODEL_PATH))
    USE_T5 = True
    print("T5 model loaded.")
else:
    USE_T5 = False
    print("WARNING: T5 model not found — using rule-based fallback.")

# ─── Basic helpers ─────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def transcribe_audio(file_path):
    result = whisper_model.transcribe(
        file_path,
        verbose        = False,
        fp16           = False,
        language       = "en",
        task           = "transcribe",
        beam_size      = 5,
        best_of        = 5,
        temperature    = 0.0,
        word_timestamps = True,
        initial_prompt = "This is a formal meeting. Speakers discuss decisions, action items and agenda points.",
        condition_on_previous_text = True,
    )
    return {
        "text":             result["text"].strip(),
        "language":         result.get("language", "en"),
        "duration_seconds": int(result.get("duration", 0) or 0),
        "segments":         result.get("segments", []),
        "words":            [w for s in result.get("segments",[]) for w in s.get("words",[])]
    }


def summarize_with_t5(text, prompt_prefix="summarize: "):
    input_text = prompt_prefix + text
    inputs = t5_tokenizer.encode(
        input_text,
        return_tensors = "pt",
        max_length     = 512,
        truncation     = True
    )
    outputs = t5_model.generate(
        inputs,
        max_length        = 300,
        min_length        = 40,
        length_penalty    = 2.0,
        num_beams         = 5,
        early_stopping    = True,
        no_repeat_ngram_size = 3,
        repetition_penalty   = 2.0,
        temperature          = 0.7,
    )
    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

def chunk_text(text, max_words=400):
    words = text.split()
    chunks = []
    step = max_words - 50
    for i in range(0, len(words), step):
        chunk = " ".join(words[i: i + max_words])
        if chunk:
            chunks.append(chunk)
    return chunks


def parse_bullet_list(text):
    items = re.split(r'\n|(?<=[.!?])\s+(?=[A-Z0-9])', text)
    cleaned = []
    for item in items:
        item = re.sub(r'^[\d\.\-\*\u2022]+\s*', '', item).strip()
        if len(item) > 10:
            cleaned.append(item)
    return cleaned if cleaned else [text.strip()]


# ─── Text cleaning & validation ────────────────────────────────────────────────
def clean_sentence(text):
    if not text:
        return ""
    text = text.strip()
    text = re.sub(r'^[,\.\s\-\*\•]+', '', text)
    text = re.sub(
        r'^(and|or|but|so|then|also|okay|well|right|basically)\s+',
        '', text, flags=re.IGNORECASE
    )
    if text:
        text = text[0].upper() + text[1:]
    text = re.sub(r'\s+', ' ', text).strip()
    if text and text[-1] not in '.!?':
        text += '.'
    return text


def deduplicate(items, threshold=0.7):
    seen = []
    result = []
    for item in items:
        normalized = re.sub(r'[^a-z0-9\s]', '', item.lower()).strip()
        is_duplicate = False
        for s in seen:
            words_new  = set(normalized.split())
            words_seen = set(s.split())
            if not words_new or not words_seen:
                continue
            overlap = len(words_new & words_seen) / max(len(words_new), len(words_seen))
            if overlap >= threshold:
                is_duplicate = True
                break
        if not is_duplicate and len(normalized) > 10:
            seen.append(normalized)
            result.append(item)
    return result


def is_valid_decision(text):
    decision_keywords = [
        'decided', 'agreed', 'approved', 'resolved', 'confirmed',
        'voted', 'concluded', 'accepted', 'rejected', 'will be',
        'shall be', 'chosen', 'selected', 'finalized', 'determined',
        'it was decided', 'it was approved',
        'team decided', 'team agreed', 'team approved',
        'was increased', 'will be increased', 'was selected',
        'was approved', 'was confirmed', 'was resolved',
    ]
    noise_phrases = [
        'this is our last meeting', 'go ahead', 'you can see',
        'called to order', 'present were', 'chaired by',
        'agenda item', 'let me', 'okay', 'i will', 'we need to',
    ]
    lower = text.lower()
    if any(noise in lower for noise in noise_phrases):
        return False
    return any(kw in lower for kw in decision_keywords)


def is_valid_action(text):
    action_keywords = [
        'will prepare', 'will submit', 'will send', 'will complete',
        'will review', 'will update', 'will follow', 'will contact',
        'will develop', 'will present', 'will finalize',
        'needs to', 'must', 'should', 'responsible for',
        'to be done', 'to be sent', 'to be reviewed',
        'by next', 'before next', 'within',
        'by march', 'by april', 'by monday', 'by friday',
        'agreed to prepare', 'agreed to send', 'will complete',
        'agreed to complete', 'agreed to submit',
    ]
    noise_phrases = [
        'this is our last meeting', 'go ahead and go through',
        'you can see', 'okay this is', 'prototype presentation',
        'called to order', 'present were', 'chaired by',
        'agenda item was',
    ]
    lower = text.lower()
    if any(noise in lower for noise in noise_phrases):
        return False
    return any(kw in lower for kw in action_keywords)


def clean_list(items, validator=None, max_items=8):
    cleaned = [clean_sentence(item) for item in items if item and len(item.strip()) > 15]
    cleaned = [c for c in cleaned if c and len(c) > 15]
    cleaned = deduplicate(cleaned)
    if validator:
        validated = [c for c in cleaned if validator(c)]
        cleaned = validated if validated else cleaned[:3]
    return cleaned[:max_items]


# ─── Metadata extraction ───────────────────────────────────────────────────────
def extract_metadata_from_text(text):
    meta  = {"members": []}
    lower = text.lower()

    date_match = re.search(
        r'\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:january|february|march|april|may|june|'
        r'july|august|september|october|november|december)\s+\d{4})',
        lower
    )
    if date_match:
        meta["date"] = date_match.group(1).title()

    time_match = re.search(r'\b(\d{1,2}:\d{2}\s*(?:am|pm)?)\b', lower)
    if time_match:
        meta["time"] = time_match.group(1).upper()

    venue_match = re.search(r"held at ([^.!?]+)", lower)
    if venue_match:
        meta["venue"] = venue_match.group(1).strip().title()

    for p in [r'chaired by ([^,.\n]+?)(?:\s+and\b|\s+held\b|\s+present\b|$)',
              r'chair(?:person)?[:\s]+([^,.\n]+?)(?:\s+and\b|\s+held\b|\s+present\b|$)',
              r'presided by ([^,.\n]+?)(?:\s+and\b|\s+held\b|\s+present\b|$)']:
        m = re.search(p, lower)
        if m:
            meta["chairperson"] = m.group(1).title().strip()
            break

    present_match = re.search(r"(?:present were|present|attendees|members present|those present|in attendance)[:\s]+([^.]+)", lower)

    if present_match:
        names_str = present_match.group(1)
        meta["participants"] = names_str.title().strip()
        name_list = re.split(r',\s*|\s+and\s+', names_str)
        meta["members"] = [
            {"name": re.sub(r"^(present were|present|attendees|members present)\s*", "", n, flags=re.IGNORECASE).title().strip(), "designation": ""}
            for n in name_list if len(n.strip()) > 2
        ]

    next_match = re.search(
        r'next meeting[^.]*?(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|'
        r'\d{1,2}\s+\w+\s+\d{4})', lower
    )
    if next_match:
        meta["next_meeting"] = next_match.group(1).title()

    return meta


# ─── Action item parser ────────────────────────────────────────────────────────
def build_action_dict(action_text):
    responsible = ""
    deadline    = ""
    by_match = re.search(r'\bby\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)', action_text)
    if by_match:
        responsible = by_match.group(1)
    date_patterns = [
        r'\b(by\s+(?:next\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|week|month))',
        r'\b(\d{1,2}[\/\-]\d{1,2}(?:[\/\-]\d{2,4})?)',
        r'\b(within\s+\d+\s+(?:days?|weeks?))',
        r'\b(by\s+(?:march|april|may|june|july|august|september|october|november|december)\s+\d{1,2})',
    ]
    for pattern in date_patterns:
        match = re.search(pattern, action_text, re.IGNORECASE)
        if match:
            deadline = match.group(1)
            break
    task = re.sub(r'\s+by\s+[A-Z][a-z]+.*$', '', action_text).strip()
    return {"task": task or action_text, "responsible": responsible, "deadline": deadline}


# ─── Agenda builder ────────────────────────────────────────────────────────────
def build_agenda_items_clean(summaries):
    items = []
    seen_discussions = []
    for i, summary in enumerate(summaries[:5]):
        sentences = [s.strip() for s in summary.split('.') if len(s.strip()) > 15]
        sentences = [clean_sentence(s) for s in sentences]
        sentences = [s for s in sentences if s]

        discussion_sentences = deduplicate(sentences)[:3]
        discussion = ' '.join(discussion_sentences)

        norm = re.sub(r'[^a-z0-9\s]', '', discussion.lower())
        is_dup = any(
            len(set(norm.split()) & set(s.split())) /
            max(len(set(norm.split())), len(set(s.split())), 1) > 0.6
            for s in seen_discussions
        )
        if is_dup:
            continue
        seen_discussions.append(norm)

        decision_sentences = [
            s for s in sentences if any(
                w in s.lower() for w in
                ['decided', 'agreed', 'approved', 'resolved', 'confirmed', 'selected', 'chosen']
            )
        ]
        items.append({
            "title":      f"Discussion point {len(items) + 1}",
            "discussion": discussion if discussion else summary[:200],
            "decision":   decision_sentences[0] if decision_sentences else "",
        })
    return items


# ─── Heuristic fallbacks ───────────────────────────────────────────────────────
def extract_decisions_heuristic(sentences):
    keywords = [
        'decided', 'agreed', 'approved', 'resolved', 'confirmed', 'voted',
        'concluded', 'determined', 'accepted', 'rejected', 'passed', 'shall be',
        'it was decided', 'it was agreed', 'it was approved',
        'was increased', 'was selected', 'was confirmed',
    ]
    noise = [
        'called to order',
        'present were',
        'chaired by',
        'agenda item',
        'meeting was called',
        'first agenda',
    ]
    decisions = [
        s for s in sentences
        if any(kw in s.lower() for kw in keywords)
        and not any(n in s.lower() for n in noise)
    ]
    return decisions[:8] if decisions else ["No specific decisions recorded."]


def extract_actions_heuristic(sentences):
    keywords = [
        'will prepare', 'will submit', 'will send', 'will complete',
        'will review', 'will update', 'will contact', 'will develop',
        'should', 'must', 'need to', 'follow up', 'responsible',
        'assigned', 'ensure', 'agreed to prepare', 'agreed to submit',
    ]
    noise = ['called to order', 'present were', 'chaired by', 'agenda item']
    return [
        s for s in sentences
        if any(kw in s.lower() for kw in keywords)
        and not any(n in s.lower() for n in noise)
    ][:8]


# ─── Confidence scoring ────────────────────────────────────────────────────────
def calculate_confidence(extracted_items, transcript):
    scores = []
    transcript_lower = transcript.lower()
    for item in extracted_items:
        item_words  = set(item.lower().split())
        trans_words = set(transcript_lower.split())
        if not item_words:
            scores.append(0.0)
            continue
        overlap = len(item_words & trans_words) / len(item_words)
        scores.append(round(overlap, 2))
    avg = round(sum(scores) / len(scores), 2) if scores else 0.0
    return avg, scores


# ─── Main extraction pipeline ──────────────────────────────────────────────────
def extract_minutes_from_transcript(transcript, metadata):
    text = transcript.strip()

    if USE_T5:
        chunks       = chunk_text(text, max_words=400)
        summaries    = [summarize_with_t5(chunk) for chunk in chunks]
        full_summary = " ".join(summaries)

        raw_decisions = parse_bullet_list(summarize_with_t5(
            text[:2000],
            "Extract only final decisions, agreements and resolutions from this meeting. "
            "Each must be a complete sentence starting with a capital letter: "))

        raw_actions = parse_bullet_list(summarize_with_t5(
            text[:2000],
            "Extract only specific tasks assigned to people in this meeting. "
            "Format each as a complete sentence starting with a capital letter: "))

        raw_points = parse_bullet_list(summarize_with_t5(
            text[:2000],
            "List the main topics discussed in this meeting. "
            "Each point must be a complete sentence starting with a capital letter. "
            "Do not repeat the same point twice: "))

        decisions    = clean_list(raw_decisions, validator=is_valid_decision)
        actions_raw  = clean_list(raw_actions,   validator=is_valid_action)
        points       = clean_list(raw_points)
        actions      = [build_action_dict(a) for a in actions_raw]
        agenda_items = build_agenda_items_clean(summaries)

    else:
        sentences    = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 20]
        decisions    = clean_list(extract_decisions_heuristic(sentences), validator=is_valid_decision)
        actions_raw  = clean_list(extract_actions_heuristic(sentences),  validator=is_valid_action)
        actions      = [build_action_dict(a) for a in actions_raw]
        all_sents    = [s for s in sentences if len(s) > 20]
        points       = clean_list(all_sents[:15])
        agenda_items = []
        full_summary = " ".join(sentences[:5])

    auto_meta = extract_metadata_from_text(text)

    # Calculate confidence scores for decisions and actions
    dec_conf, _ = calculate_confidence(decisions, text)
    act_conf, _ = calculate_confidence(
        [a.get("task", str(a)) if isinstance(a, dict) else str(a) for a in actions],
        text
    )

    return {
        "title":        metadata.get("meeting_title") or "Meeting Minutes",
        "organization": metadata.get("organization") or "",
        "department":   metadata.get("department") or "",
        "meeting_no":   str(Meeting.query.count() + 1),
        "date":         metadata.get("meeting_date") or auto_meta.get("date") or datetime.today().strftime("%B %d, %Y"),
        "time":         metadata.get("meeting_time") or auto_meta.get("time") or "",
        "venue":        metadata.get("venue") or auto_meta.get("venue") or "",
        "duration":     str(round(metadata.get("duration_seconds", 0) / 60)) or "—",
        "chairperson":  metadata.get("chairperson") or auto_meta.get("chairperson") or "",
        "participants": metadata.get("participants") or auto_meta.get("participants") or "",
        "members":      auto_meta.get("members") or [],
        "summary":      full_summary,
        "agenda_items": agenda_items,
        "points":       points,
        "decisions":    decisions,
        "actions":      actions,
        "next_meeting": auto_meta.get("next_meeting") or "",
        "transcript":   text,
        "decision_confidence": dec_conf,
        "action_confidence":   act_conf,
    }


# ─── Word document generator ───────────────────────────────────────────────────
def _add_heading(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0x1A, 0x18, 0x14)


def generate_docx(data):
    doc     = Document()
    section = doc.sections[0]
    section.top_margin    = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin   = Inches(1.2)
    section.right_margin  = Inches(1.2)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run((data.get("organization") or "").upper())
    r.bold = True
    r.font.size = Pt(13)

    if data.get("department"):
        p2 = doc.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.add_run(data["department"]).font.size = Pt(12)

    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = p3.add_run("MINUTES OF MEETING")
    r3.bold = True
    r3.font.size = Pt(11)

    doc.add_paragraph()

    t = doc.add_table(rows=3, cols=4)
    t.style = "Table Grid"
    rows_data = [
        ["Meeting No.", data.get("meeting_no", "—"), "Date",  data.get("date", "—")],
        ["Venue",       data.get("venue", "—"),      "Time",  data.get("time", "—")],
        ["Chairperson", data.get("chairperson", "—"), "",     ""],
    ]
    for ri, rd in enumerate(rows_data):
        for ci, ct in enumerate(rd):
            cell = t.rows[ri].cells[ci]
            cell.text = ct
            if ci in (0, 2):
                for run in cell.paragraphs[0].runs:
                    run.bold = True

    doc.add_paragraph()
    _add_heading(doc, "MEMBERS PRESENT")
    mt = doc.add_table(rows=1, cols=4)
    mt.style = "Table Grid"
    for i, h in enumerate(["S.N.", "Name", "Designation", "Signature"]):
        c = mt.rows[0].cells[i]
        c.text = h
        for r in c.paragraphs[0].runs:
            r.bold = True
    members = data.get("members") or []
    if not members and data.get("participants"):
        members = [{"name": n.strip(), "designation": ""} for n in data["participants"].split(",")]
    for i, m in enumerate(members):
        row = mt.add_row()
        row.cells[0].text = f"{i+1}."
        row.cells[1].text = m.get("name", "") if isinstance(m, dict) else str(m)
        row.cells[2].text = m.get("designation", "") if isinstance(m, dict) else ""

    doc.add_paragraph()
    _add_heading(doc, "AGENDA AND DISCUSSIONS")
    for i, item in enumerate(data.get("agenda_items", []), 1):
        p = doc.add_paragraph()
        p.add_run(f"Agenda {i}: {item.get('title', '')}").bold = True
        doc.add_paragraph(item.get("discussion", ""))
        if item.get("decision"):
            dp = doc.add_paragraph()
            dp.add_run("Decision: ").bold = True
            dp.add_run(item["decision"])
        doc.add_paragraph()

    _add_heading(doc, "KEY POINTS DISCUSSED")
    for point in data.get("points", []):
        doc.add_paragraph(f"• {point}")

    doc.add_paragraph()
    _add_heading(doc, "KEY DECISIONS MADE")
    for d in data.get("decisions", []):
        doc.add_paragraph(f"• {d}")

    doc.add_paragraph()
    _add_heading(doc, "ACTION ITEMS / TO-DO LIST")
    at = doc.add_table(rows=1, cols=4)
    at.style = "Table Grid"
    for i, h in enumerate(["#", "Task", "Responsible", "Deadline"]):
        c = at.rows[0].cells[i]
        c.text = h
        for r in c.paragraphs[0].runs:
            r.bold = True
    for i, action in enumerate(data.get("actions", []), 1):
        row = at.add_row()
        row.cells[0].text = f"{i}."
        row.cells[1].text = action.get("task", str(action)) if isinstance(action, dict) else str(action)
        row.cells[2].text = action.get("responsible", "—") if isinstance(action, dict) else "—"
        row.cells[3].text = action.get("deadline", "—")    if isinstance(action, dict) else "—"

    doc.add_paragraph()
    closing = "There being no further business, the meeting was formally closed."
    if data.get("next_meeting"):
        closing += f" The next meeting is scheduled for {data['next_meeting']}."
    doc.add_paragraph(closing)

    doc.add_paragraph()
    doc.add_paragraph()

    sig = doc.add_table(rows=2, cols=2)
    sig.rows[0].cells[0].text = "................................."
    sig.rows[0].cells[1].text = "................................."
    sig.rows[1].cells[0].text = 'Secretary (Signature: ___________________)'
    sig.rows[1].cells[1].text = 'Chairperson / HOD (Signature: ___________________)'
    for row in sig.rows:
        for cell in row.cells:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    filename = f"minutes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    filepath = OUTPUT_FOLDER / filename
    doc.save(str(filepath))
    return str(filepath)


# ─── Routes ────────────────────────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        if (request.form.get("username") == ADMIN_USERNAME and
                request.form.get("password") == ADMIN_PASSWORD):
            session["logged_in"] = True
            return redirect(url_for("index"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/", methods=["GET"])
@login_required
def index():
    return render_template("index.html", error=None)


@app.route("/generate", methods=["POST"])
@login_required
def generate():
    if "audio_file" not in request.files:
        return render_template("index.html", error="No audio file uploaded.")

    audio = request.files["audio_file"]
    if audio.filename == "" or not allowed_file(audio.filename):
        return render_template("index.html", error="Please upload a valid audio file.")

    ext      = audio.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = UPLOAD_FOLDER / filename
    audio.save(str(filepath))

    metadata = {
        "meeting_title": request.form.get("meeting_title", "").strip(),
        "organization":  request.form.get("organization", "").strip(),
        "department":    request.form.get("department", "").strip(),
        "meeting_date":  request.form.get("meeting_date", "").strip(),
        "meeting_time":  request.form.get("meeting_time", "").strip(),
        "venue":         request.form.get("venue", "").strip(),
        "chairperson":   request.form.get("chairperson", "").strip(),
        "participants":  request.form.get("participants", "").strip(),
        "instructions":  request.form.get("instructions", "").strip(),
    }

    try:
        transcription = transcribe_audio(str(filepath))
        metadata["duration_seconds"] = transcription["duration_seconds"]
    except Exception as e:
        return render_template("index.html", error=f"Transcription failed: {str(e)}")

    try:
        minutes_data = extract_minutes_from_transcript(transcription["text"], metadata)
    except Exception as e:
        return render_template("index.html", error=f"Minutes extraction failed: {str(e)}")

    try:
        docx_path = generate_docx(minutes_data)
    except Exception as e:
        docx_path = None
        print(f"DOCX generation error: {e}")

    meeting_id = None
    try:
        meeting = Meeting(
            title        = minutes_data.get("title", ""),
            organization = minutes_data.get("organization", ""),
            department   = minutes_data.get("department", ""),
            date         = minutes_data.get("date", ""),
            duration     = minutes_data.get("duration", ""),
            transcript   = minutes_data.get("transcript", ""),
            decisions    = json.dumps(minutes_data.get("decisions", [])),
            actions      = json.dumps(minutes_data.get("actions", [])),
            points       = json.dumps(minutes_data.get("points", [])),
            docx_path    = docx_path or "",
        )
        db.session.add(meeting)
        db.session.commit()
        meeting_id = meeting.id
        print(f"Meeting saved to database with id {meeting_id}")
    except Exception as e:
        print(f"Database save error: {e}")

    session["minutes_data"] = minutes_data
    session["docx_path"]    = docx_path

    return render_template("minutes.html", data=minutes_data, meeting_id=meeting_id)


# ─── History ──────────────────────────────────────────────────────────────────
@app.route("/history")
@login_required
def history():
    meetings = Meeting.query.order_by(Meeting.created_at.desc()).all()

    total_decisions = sum(m.dec_count for m in meetings)
    total_actions   = sum(m.act_count for m in meetings)
    total_duration  = 0
    for m in meetings:
        try:
            total_duration += int(m.duration or 0)
        except (ValueError, TypeError):
            pass

    return render_template(
        "history.html",
        meetings        = meetings,
        total_meetings  = len(meetings),
        total_decisions = total_decisions,
        total_actions   = total_actions,
        total_duration  = total_duration,
    )


# ─── Download by meeting ID ───────────────────────────────────────────────────
@app.route("/download/<int:meeting_id>")
@login_required
def download_by_id(meeting_id):
    meeting = Meeting.query.get_or_404(meeting_id)

    if meeting.docx_path and Path(meeting.docx_path).exists():
        docx_path = meeting.docx_path
    else:
        data = {
            "title":        meeting.title,
            "organization": meeting.organization,
            "department":   meeting.department,
            "date":         meeting.date,
            "duration":     meeting.duration,
            "decisions":    meeting.dec_list,
            "actions":      meeting.act_list,
            "points":       meeting.pts_list,
            "members":      [],
            "agenda_items": [],
            "next_meeting": "",
            "venue":        "",
            "time":         "",
            "chairperson":  "",
            "meeting_no":   str(Meeting.query.count()),
            "participants": "",
        }
        try:
            docx_path = generate_docx(data)
            meeting.docx_path = docx_path
            db.session.commit()
        except Exception as e:
            print(f"DOCX rebuild error: {e}")
            return redirect(url_for("history"))

    safe_title    = re.sub(r'[^\w\s-]', '', meeting.title or "Minutes").strip().replace(' ', '_')
    download_name = f"{safe_title}_{meeting.date or 'meeting'}.docx"

    return send_file(
        docx_path,
        as_attachment=True,
        download_name=download_name,
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


# ─── Download latest (session-based) ─────────────────────────────────────────
@app.route("/download")
@login_required
def download():
    docx_path = session.get("docx_path")
    if not docx_path or not Path(docx_path).exists():
        data = session.get("minutes_data")
        if not data:
            return redirect(url_for("index"))
        docx_path = generate_docx(data)

    return send_file(
        docx_path,
        as_attachment=True,
        download_name=f"meeting_minutes_{datetime.now().strftime('%Y-%m-%d')}.docx",
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


# ─── Delete ───────────────────────────────────────────────────────────────────
@app.route("/delete/<int:meeting_id>")
@login_required
def delete_meeting(meeting_id):
    meeting = Meeting.query.get_or_404(meeting_id)
    if meeting.docx_path:
        try:
            Path(meeting.docx_path).unlink(missing_ok=True)
        except Exception:
            pass
    db.session.delete(meeting)
    db.session.commit()
    return redirect(url_for("history"))


@app.route("/evaluate")
@login_required
def evaluate_page():
    return render_template("evaluation.html")

# ─── Create tables and run ────────────────────────────────────────────────────
with app.app_context():
    db.create_all()

if __name__ == "__main__":
    app.run(debug=True, port=5000)