import glob
import hashlib
import html
import os
import re
import time
import urllib.parse
import uuid
from datetime import datetime, timezone

import certifi
import docx
import google.generativeai as genai
import joblib
import pandas as pd
import PyPDF2
import requests
import streamlit as st
from authlib.integrations.requests_client import OAuth2Session
from pymongo import MongoClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_project_file(filename):
    direct_path = os.path.join(BASE_DIR, filename)
    if os.path.exists(direct_path):
        return direct_path
    matches = glob.glob(os.path.join(BASE_DIR, "**", filename), recursive=True)
    return matches[0] if matches else direct_path


VEC_PATH = find_project_file("tfidf_vectorizer.pkl")
CLF_PATH = find_project_file("logistic_regression_validator.pkl")
SAMPLE_CSV_PATH = find_project_file("spark_sample_30.csv")

st.set_page_config(
    page_title="BugTriage-NLP",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# CUSTOM CSS (CLEAN CONSOLE DESIGN, NO EMOJIS)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        .hero-header {
            padding: 1.15rem 1.4rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            background: rgba(15, 118, 110, 0.05);
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.2rem 0;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            opacity: 0.85;
            margin: 0 0 0.75rem 0;
        }

        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            border: 1px solid transparent;
        }
        .pill-ai {
            background: rgba(37, 99, 235, 0.14);
            color: #2563eb;
            border-color: rgba(37, 99, 235, 0.35);
        }
        .pill-local {
            background: rgba(15, 118, 110, 0.12);
            color: #0f766e;
            border-color: rgba(15, 118, 110, 0.32);
        }
        .pill-pass {
            background: rgba(22, 163, 74, 0.13);
            color: #15803d;
            border-color: rgba(22, 163, 74, 0.32);
        }
        .pill-fail {
            background: rgba(220, 38, 38, 0.12);
            color: #dc2626;
            border-color: rgba(220, 38, 38, 0.32);
        }
        .pill-warn {
            background: rgba(217, 119, 6, 0.13);
            color: #b45309;
            border-color: rgba(217, 119, 6, 0.32);
        }
        .pill-neutral {
            background: rgba(100, 116, 139, 0.13);
            color: inherit;
            border-color: rgba(100, 116, 139, 0.3);
        }

        .phase-title {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.7;
            margin-bottom: 0.35rem;
        }

        .result-box {
            padding: 0.75rem 0.9rem;
            border-radius: 8px;
            border: 1px solid rgba(128, 128, 128, 0.24);
            background: rgba(128, 128, 128, 0.04);
            margin: 0.45rem 0;
        }
        .result-box-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-bottom: 0.35rem;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .result-box-body {
            font-size: 0.87rem;
            line-height: 1.45;
            opacity: 0.92;
        }

        div.stButton > button[kind="primary"] {
            background-color: #0f766e !important;
            color: #ffffff !important;
            border-color: #0f766e !important;
            border-radius: 7px;
            font-weight: 600;
            transition: all 0.18s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #0d5e58 !important;
            border-color: #0d5e58 !important;
            box-shadow: 0 3px 8px rgba(15, 118, 110, 0.25);
        }
        div.stButton > button[kind="secondary"] {
            border-radius: 7px;
            font-weight: 500;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_pill(label, css_class="pill-neutral"):
    safe_label = html.escape(str(label))
    return f'<span class="status-pill {css_class}">{safe_label}</span>'


def render_result_card(title, status_text, engine_text, used_ai, body_text, status_ok=None):
    if status_ok is True:
        status_pill = render_pill(status_text, "pill-pass")
    elif status_ok is False:
        status_pill = render_pill(status_text, "pill-fail")
    else:
        status_pill = render_pill(status_text, "pill-warn")

    engine_pill = render_pill(
        "AI is used" if used_ai else engine_text,
        "pill-ai" if used_ai else "pill-local",
    )
    safe_title = html.escape(str(title))
    safe_body = html.escape(str(body_text))
    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-box-header">
                <span>{safe_title}</span>
                <span style="display:flex; gap:0.35rem; flex-wrap:wrap;">
                    {status_pill}
                    {engine_pill}
                </span>
            </div>
            <div class="result-box-body">{safe_body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# DOCUMENT PARSER
# ---------------------------------------------------------
def extract_text_from_file(uploaded_file):
    try:
        if uploaded_file.name.endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            return "\n".join(
                [page.extract_text() for page in pdf_reader.pages if page.extract_text()]
            )
        elif uploaded_file.name.endswith(".docx"):
            doc = docx.Document(uploaded_file)
            return "\n".join([para.text for para in doc.paragraphs])
        elif uploaded_file.name.endswith(".txt"):
            return uploaded_file.getvalue().decode("utf-8")
        return ""
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return ""


# ---------------------------------------------------------
# OAUTH 2.0 LOGIN LOGIC (GITHUB ONLY)
# ---------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.user = None


def handle_oauth_login():
    st.sidebar.markdown("### Account")

    if "github" not in st.secrets:
        st.sidebar.warning("GitHub OAuth secrets missing. Exporting disabled.")
        return

    if st.session_state.user is None:
        st.sidebar.info("Sign in to save history and export tickets.")
        query_params = st.query_params

        if "code" in query_params:
            code = query_params["code"]
            provider = query_params.get("state")

            if provider == "github":
                try:
                    gh_cfg = st.secrets["github"]
                    client = OAuth2Session(
                        gh_cfg["client_id"],
                        gh_cfg["client_secret"],
                        redirect_uri=gh_cfg["redirect_uri"],
                    )
                    token = client.fetch_token(
                        "https://github.com/login/oauth/access_token", code=code
                    )
                    resp = client.get("https://api.github.com/user")
                    user_info = resp.json()
                    login_handle = user_info.get("login") or "github_user"
                    st.session_state.user = {
                        "name": user_info.get("name") or login_handle,
                        "email": user_info.get("email") or f"{login_handle}@github.user",
                        "provider": "GitHub",
                        "access_token": token.get("access_token"),
                    }
                    st.query_params.clear()
                    st.rerun()
                except Exception as e:
                    st.sidebar.error(f"GitHub Login Failed: {e}")

        gh_cfg = st.secrets["github"]
        gh_auth_url = (
            f"https://github.com/login/oauth/authorize?"
            f"client_id={gh_cfg['client_id']}&"
            f"redirect_uri={urllib.parse.quote(gh_cfg['redirect_uri'])}&"
            f"scope=repo%20user:email&state=github"
        )
        st.sidebar.link_button("Sign in with GitHub", gh_auth_url, use_container_width=True)

    else:
        st.sidebar.success(f"Signed in as: **{st.session_state.user['name']}**")
        if st.sidebar.button("Sign out", use_container_width=True):
            st.session_state.user = None
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.session_state.prd_text = ""

            for key in [
                "current_report",
                "prediction",
                "confidence",
                "coherence_status",
                "coherence_reason",
                "combined_verdict",
                "combined_details",
                "draft_report",
                "phase1_ms",
                "phase2_ms",
                "duplicates",
                "coherence_confidence",
                "coherence_details",
            ]:
                if key in st.session_state:
                    del st.session_state[key]

            st.query_params.clear()
            st.rerun()


# ---------------------------------------------------------
# CORE SYSTEM INIT
# ---------------------------------------------------------
GEMINI_API_KEY = st.secrets.get("GOOGLE_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


@st.cache_resource
def load_chat_model():
    if not GEMINI_API_KEY:
        return None, ""
    try:
        available = [
            m.name
            for m in genai.list_models()
            if "generateContent" in m.supported_generation_methods
        ]
        # Prioritize fastest flash-lite models first to minimize Coherence & PRD latency
        preferred = [
            "models/gemini-3.5-flash-lite",
            "models/gemini-2.5-flash-lite",
            "models/gemini-2.0-flash-lite",
            "models/gemini-3.8-flash",
            "models/gemini-2.5-flash",
            "models/gemini-2.0-flash",
        ]
        target = next(
            (m for m in preferred if m in available),
            available[0] if available else None,
        )
        if not target:
            return None, ""
        model = genai.GenerativeModel(
            model_name=target,
            system_instruction="You are an expert Software QA triage specialist. Be concise and direct.",
        )
        return model, target
    except Exception:
        return None, ""


@st.cache_resource
def load_local_ml_pipeline():
    return joblib.load(VEC_PATH), joblib.load(CLF_PATH)


@st.cache_data
def load_sample_tickets():
    return (
        pd.read_csv(SAMPLE_CSV_PATH, encoding="utf-8")
        if os.path.exists(SAMPLE_CSV_PATH)
        else None
    )


chat_model, chat_model_name = load_chat_model()
gemini_available = chat_model is not None
vectorizer, validator = load_local_ml_pipeline()
sample_df = load_sample_tickets()


@st.cache_resource
def init_mongo():
    try:
        client = MongoClient(
            st.secrets["MONGO_URI"],
            serverSelectionTimeoutMS=5000,
            tlsCAFile=certifi.where(),
        )
        client.admin.command("ping")
        db = client["bugtriage_nlp_db"]
        db.sessions.create_index("session_id", unique=True)
        db.sessions.create_index("user_email")
        db.sessions.create_index([("timestamp", -1)])
        return db
    except Exception as e:
        st.sidebar.error(f"Failed to connect to MongoDB: {e}")
        return None


db = init_mongo()


def create_session(
    session_id,
    user_email,
    bug_report,
    prediction,
    confidence,
    coherence_status="PENDING",
    coherence_reason="",
    p1_ms=0,
    p2_ms=0,
):
    if db is None:
        return
    clean_one_line = " ".join(bug_report.split())
    title = (
        clean_one_line[:35] + "..."
        if len(clean_one_line) > 35
        else (clean_one_line or "Untitled Report")
    )
    doc = {
        "session_id": session_id,
        "user_email": user_email,
        "title": title,
        "bug_report": bug_report,
        "prediction": prediction,
        "confidence": confidence,
        "coherence_status": coherence_status,
        "coherence_reason": coherence_reason,
        "phase1_ms": p1_ms,
        "phase2_ms": p2_ms,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    db.sessions.update_one({"session_id": session_id}, {"$set": doc}, upsert=True)


def save_message(session_id, role, content):
    if db is None:
        return
    db.chat_history.insert_one(
        {
            "session_id": session_id,
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
    )


def check_for_duplicates(current_text, current_session_id):
    if db is None:
        return []
    past_sessions = list(
        db.sessions.find(
            {"session_id": {"$ne": current_session_id}},
            {"bug_report": 1, "title": 1, "session_id": 1},
        )
    )
    if not past_sessions:
        return []

    past_texts = [s.get("bug_report", "") for s in past_sessions]
    vec_current = vectorizer.transform([current_text])
    vec_past = vectorizer.transform(past_texts)
    sim_scores = cosine_similarity(vec_current, vec_past)[0]

    duplicates = []
    for idx, score in enumerate(sim_scores):
        if score >= 0.85:
            duplicates.append(
                {
                    "title": past_sessions[idx].get("title"),
                    "score": round(score * 100, 2),
                }
            )
    return sorted(duplicates, key=lambda x: x["score"], reverse=True)


def predict_component_local(text):
    text_lower = text.lower()
    if any(w in text_lower for w in ["database", "sql", "mongo", "query", "table"]):
        return "Backend / Database"
    if any(w in text_lower for w in ["ui", "button", "css", "frontend", "design", "color"]):
        return "Frontend / UI"
    if any(w in text_lower for w in ["api", "timeout", "network", "server", "endpoint", "500"]):
        return "Network / API"
    return "Core / Uncategorized"


def evaluate_phase1_structure(report_text: str):
    clean_input = report_text.strip()
    text_lower = clean_input.lower()

    features = vectorizer.transform([clean_input])
    proba = validator.predict_proba(features)[0]
    classes = list(validator.classes_)

    valid_idx = (
        classes.index("Valid")
        if "Valid" in classes
        else (classes.index(1) if 1 in classes else -1)
    )
    valid_conf = round(
        float((proba[valid_idx] * 100) if valid_idx != -1 else (max(proba) * 100)),
        2,
    )

    has_structure = (
        ("steps" in text_lower or "reproduce" in text_lower)
        and ("expected" in text_lower or "actual" in text_lower)
    )

    if len(clean_input.split()) < 15:
        return "Missing_Details", valid_conf
    if valid_conf >= 50.0 or (has_structure and valid_conf >= 40.0):
        return "Valid", valid_conf
    return "Missing_Details", valid_conf


# ---------------------------------------------------------
# PHASE 2: FAST LOCAL COHERENCE & PRD CHECKERS + OPTIONAL GEMINI
# ---------------------------------------------------------
SOFTWARE_TERMS = {
    "software",
    "system",
    "application",
    "app",
    "website",
    "webpage",
    "browser",
    "database",
    "sql",
    "mongo",
    "api",
    "endpoint",
    "server",
    "network",
    "request",
    "response",
    "login",
    "logout",
    "authentication",
    "authorization",
    "password",
    "account",
    "user",
    "button",
    "form",
    "interface",
    "ui",
    "ux",
    "frontend",
    "backend",
    "function",
    "feature",
    "code",
    "program",
    "script",
    "error",
    "exception",
    "crash",
    "bug",
    "defect",
    "issue",
    "page",
    "screen",
    "upload",
    "download",
    "file",
    "query",
    "table",
    "timeout",
    "loading",
    "submit",
    "save",
    "install",
    "version",
    "mobile",
    "android",
    "ios",
    "test",
    "testing",
    "performance",
    "configuration",
    "cache",
    "permission",
    "data",
}

EXPECTED_TERMS = [
    "expected",
    "should",
    "intended",
    "expected result",
    "expected behavior",
]
ACTUAL_TERMS = [
    "actual",
    "observed",
    "currently",
    "instead",
    "actual result",
    "actual behavior",
]
STEP_TERMS = [
    "steps to reproduce",
    "reproduction steps",
    "steps",
    "step 1",
    "reproduce",
    "when i",
]

CONTRADICTION_RULES = [
    (
        r"\b(?:can|able to|successfully)\s+(?:log in|login)\b",
        r"\b(?:cannot|can't|unable to|fails to)\s+(?:log in|login)\b",
        "Conflicting login claims",
    ),
    (
        r"\b(?:data|record|changes?)\s+(?:is|are)?\s*(?:saved|stored)\b",
        r"\b(?:data|record|changes?)\s+(?:is|are)?\s*(?:not saved|not stored|unsaved)\b",
        "Conflicting data-persistence claims",
    ),
    (
        r"\b(?:button|control)\s+(?:is|appears)?\s*enabled\b",
        r"\b(?:button|control)\s+(?:is|appears)?\s*disabled\b",
        "Conflicting button-state claims",
    ),
    (
        r"\b(?:page|application|system)\s+(?:loads|opens|works|responds)\b",
        r"\b(?:page|application|system)\s+(?:does not load|doesn't load|fails to open|is not responding)\b",
        "Conflicting system-state claims",
    ),
    (
        r"\b(?:user|admin)\s+(?:has|have)\s+access\b",
        r"\b(?:user|admin)\s+(?:does not|doesn't|has no)\s+access\b",
        "Conflicting access claims",
    ),
]

ABSURD_PATTERNS = [
    r"\b(?:toaster|bread|pumpernickel|celery|potato|soup|seagulls|purple|caramelize|origami|swan|hieroglyphics)\b",
    r"\b(?:smells like|tastes like|singing|humming|stare intensely|facing north|whisper a polite apology)\b",
    r"\b(?:sentient|unionized|smooth jazz|victorian ghost|sun blowing up|line of time)\b",
    r"\b(?:windows 1998 se|soup edition)\b",
]

# Pre-compiled patterns for fast local execution
_COMPILED_SOFTWARE_TERMS = {
    term: re.compile(r"\b" + re.escape(term) + r"\b") for term in SOFTWARE_TERMS
}
_COMPILED_TECH_PATTERNS = [
    re.compile(r"\bhttps?://"),
    re.compile(r"\b(?:500|404|401|403|502|503)\b"),
    re.compile(r"\b(?:exception|traceback|stack trace|failed|failure)\b"),
    re.compile(r"\b(?:click|tap|select|enter|navigate|open|submit)\b"),
]
_COMPILED_CONTRADICTIONS = [
    (re.compile(pos), re.compile(neg), label) for pos, neg, label in CONTRADICTION_RULES
]
_COMPILED_ABSURD = [re.compile(p) for p in ABSURD_PATTERNS]
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_EXPECTED_CLAUSE_RE = re.compile(
    r"(?:expected(?: result| behavior)?|should be)\s*[:\-]?\s*(.{5,220})", re.IGNORECASE
)
_ACTUAL_CLAUSE_RE = re.compile(
    r"(?:actual(?: result| behavior)?|observed)\s*[:\-]?\s*(.{5,220})", re.IGNORECASE
)

_STOPWORDS_LIGHT = {
    "the", "and", "for", "with", "that", "this", "from", "when", "then", "into",
    "have", "will", "should", "must", "could", "would", "user", "users", "system",
    "expected", "actual", "result", "behavior", "steps", "reproduce", "page",
    "does", "not", "are", "was", "were", "can", "able", "after", "before",
}


def _has_any(text, phrases):
    return any(p in text for p in phrases)


def calculate_relevance_score(text):
    lower = text.lower()
    matched = sorted(
        {
            term
            for term, pattern in _COMPILED_SOFTWARE_TERMS.items()
            if pattern.search(lower)
        }
    )
    pattern_hits = sum(bool(p.search(lower)) for p in _COMPILED_TECH_PATTERNS)
    score = min(75, len(matched) * 7.5)
    score += min(15, pattern_hits * 5)
    if _has_any(lower, EXPECTED_TERMS + ACTUAL_TERMS + STEP_TERMS):
        score += 10
    return round(min(100, score), 1), matched


def calculate_sentence_similarity(text):
    sentences = [
        re.sub(r"\s+", " ", x).strip()
        for x in _SENTENCE_SPLIT_RE.split(text)
        if len(x.strip().split()) >= 3
    ]
    if len(sentences) < 2:
        return None
    try:
        local_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = local_vec.fit_transform(sentences)
        sim = cosine_similarity(matrix)
        vals = [
            float(sim[i, j])
            for i in range(len(sentences))
            for j in range(i + 1, len(sentences))
        ]
        return round(100 * sum(vals) / len(vals), 1) if vals else None
    except ValueError:
        return None


def detect_contradictions(text):
    lower = text.lower()
    findings = []
    for pos_re, neg_re, label in _COMPILED_CONTRADICTIONS:
        if pos_re.search(lower) and neg_re.search(lower):
            findings.append(label)

    expected = _EXPECTED_CLAUSE_RE.search(lower)
    actual = _ACTUAL_CLAUSE_RE.search(lower)
    if expected and actual:
        e, a = expected.group(1), actual.group(1)
        opposites = [
            ("visible", "not visible"),
            ("displayed", "not displayed"),
            ("enabled", "disabled"),
            ("successful", "failed"),
            ("accepted", "rejected"),
            ("present", "missing"),
            ("connected", "disconnected"),
            ("saved", "not saved"),
        ]
        for positive, negative in opposites:
            if (positive in e and negative in a) or (negative in e and positive in a):
                findings.append(f"Expected and actual conflict: {positive}/{negative}")
    return list(dict.fromkeys(findings))


def _split_prd_clauses(prd_text: str):
    raw_chunks = [
        re.sub(r"\s+", " ", chunk).strip()
        for chunk in _SENTENCE_SPLIT_RE.split(prd_text or "")
        if len(chunk.strip().split()) >= 4
    ]
    if not raw_chunks and prd_text and prd_text.strip():
        return [re.sub(r"\s+", " ", prd_text).strip()]
    return raw_chunks


def extract_relevant_prd_context(bug_report: str, prd_text: str, max_chars: int = 1200) -> str:
    """Select only the highest-relevance PRD clauses to cut Gemini token latency."""
    clean_prd = (prd_text or "").strip()
    if len(clean_prd) <= max_chars:
        return clean_prd

    clauses = _split_prd_clauses(clean_prd)
    if not clauses:
        return clean_prd[:max_chars]

    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vec.fit_transform([bug_report] + clauses)
        sims = cosine_similarity(matrix[0:1], matrix[1:])[0]
        ranked_indices = sorted(range(len(clauses)), key=lambda i: sims[i], reverse=True)
    except ValueError:
        ranked_indices = list(range(len(clauses)))

    chosen_indices = []
    total_len = 0
    for idx in ranked_indices:
        clause_len = len(clauses[idx]) + 2
        if total_len + clause_len > max_chars and chosen_indices:
            continue
        chosen_indices.append(idx)
        total_len += clause_len
        if total_len >= max_chars:
            break

    chosen_indices.sort()
    return "\n".join(clauses[i] for i in chosen_indices)


def verify_prd_local(bug_report: str, prd_text: str):
    """Fast local TF-IDF and rule-based PRD alignment verification (<10ms)."""
    if not prd_text or not prd_text.strip():
        return "NOT FOLLOWED", "Local TF-IDF: No PRD document provided.", 0.0, ""

    clauses = _split_prd_clauses(prd_text)
    if not clauses:
        return "NOT FOLLOWED", "Local TF-IDF: No readable requirement clauses found in PRD.", 0.0, ""

    expected_match = _EXPECTED_CLAUSE_RE.search(bug_report)
    query_text = (
        f"{expected_match.group(1)} {bug_report}" if expected_match else bug_report
    )

    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vec.fit_transform([query_text] + clauses)
        sims = cosine_similarity(matrix[0:1], matrix[1:])[0]
        best_idx = int(sims.argmax())
        best_score = float(sims[best_idx])
    except ValueError:
        best_idx = 0
        best_score = 0.0

    best_clause = clauses[best_idx]
    best_clause_lower = best_clause.lower()
    expected_lower = (expected_match.group(1) if expected_match else bug_report).lower()

    # Check direct polarity / out-of-scope conflicts between expected behavior and PRD clause
    negation_markers = ("must not", "shall not", "not supported", "out of scope", "disabled", "prohibited", "cannot")
    positive_markers = ("should allow", "must allow", "enabled", "supported", "can ", "able to")

    prd_neg = any(m in best_clause_lower for m in negation_markers)
    exp_pos = any(m in expected_lower for m in positive_markers)
    prd_pos = any(m in best_clause_lower for m in ("must ", "shall ", "enabled", "supported"))
    exp_neg = any(m in expected_lower for m in ("must not", "should not", "disabled", "not allow"))

    query_tokens = {
        w for w in re.findall(r"\b[a-z0-9]{4,}\b", query_text.lower()) if w not in _STOPWORDS_LIGHT
    }
    clause_tokens = {
        w for w in re.findall(r"\b[a-z0-9]{4,}\b", best_clause_lower) if w not in _STOPWORDS_LIGHT
    }
    overlap_terms = sorted(query_tokens & clause_tokens)

    snippet = best_clause[:180] + ("..." if len(best_clause) > 180 else "")
    sim_pct = round(best_score * 100, 1)

    if (prd_neg and exp_pos) or (prd_pos and exp_neg):
        return (
            "NOT FOLLOWED",
            f"Local TF-IDF ({sim_pct}% match): Expected behavior conflicts with PRD clause \"{snippet}\".",
            sim_pct,
            best_clause,
        )

    if best_score >= 0.12 or len(overlap_terms) >= 2:
        terms_note = f" (shared terms: {', '.join(overlap_terms[:5])})" if overlap_terms else ""
        return (
            "FOLLOWED",
            f"Local TF-IDF ({sim_pct}% match){terms_note}: Aligns with PRD clause \"{snippet}\".",
            sim_pct,
            best_clause,
        )

    return (
        "NOT FOLLOWED",
        f"Local TF-IDF ({sim_pct}% match): Bug report shows insufficient alignment with PRD requirements (closest: \"{snippet}\").",
        sim_pct,
        best_clause,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_gemini_generate(prompt_hash: str, prompt_text: str, model_name: str, max_tokens: int) -> str:
    """Cache deterministic Gemini classification results by SHA-256 hash."""
    _ = prompt_hash
    _ = model_name
    resp = chat_model.generate_content(
        prompt_text,
        generation_config=genai.types.GenerationConfig(
            temperature=0.0,
            max_output_tokens=max_tokens,
        ),
        request_options={"timeout": 10.0},
    )
    return (resp.text or "").strip()


def _call_gemini_fast(prompt_text: str, max_tokens: int = 120) -> str:
    prompt_hash = hashlib.sha256(f"{chat_model_name}:{max_tokens}:{prompt_text}".encode("utf-8")).hexdigest()
    return _cached_gemini_generate(prompt_hash, prompt_text, chat_model_name, max_tokens)


def _compute_local_coherence_baseline(text: str):
    lower = text.lower()
    words = re.findall(r"\b\w+\b", text)
    relevance, matched = calculate_relevance_score(text)
    similarity = calculate_sentence_similarity(text)
    contradictions = detect_contradictions(text)
    absurd_hits = [p for p in _COMPILED_ABSURD if p.search(lower)]

    has_expected = _has_any(lower, EXPECTED_TERMS)
    has_actual = _has_any(lower, ACTUAL_TERMS)
    has_steps = _has_any(lower, STEP_TERMS)
    section_count = sum([has_expected, has_actual, has_steps])

    confidence = 25 + min(30, relevance * 0.30) + section_count * 10
    if similarity is not None:
        confidence += min(15, similarity * 0.15)
    if len(words) >= 30:
        confidence += 5
    if contradictions or absurd_hits:
        confidence = max(confidence, 75)
    confidence = round(min(95, confidence), 1)

    metrics = {
        "relevance": relevance,
        "similarity": similarity,
        "contradictions": contradictions,
        "matched_terms": matched,
        "word_count": len(words),
        "has_steps": has_steps,
        "has_expected": has_expected,
        "has_actual": has_actual,
        "absurd_hits": len(absurd_hits),
        "coherence_engine": "Local Rules",
        "coherence_used_ai": False,
        "section_count": section_count,
    }
    return confidence, metrics, absurd_hits, contradictions, words, relevance, section_count


def _evaluate_local_coherence_verdict(confidence, metrics, absurd_hits, contradictions, words, relevance, section_count):
    metrics["coherence_engine"] = "Local Rules"
    metrics["coherence_used_ai"] = False

    if absurd_hits:
        return (
            "CONTRADICTORY",
            "Local rule check: Detected surreal, satirical, or physically impossible claims.",
            confidence,
            metrics,
        )
    if contradictions:
        return (
            "CONTRADICTORY",
            "Local rule check: " + "; ".join(contradictions),
            confidence,
            metrics,
        )
    if len(words) < 15:
        return (
            "UNVERIFIED",
            "Local rule check: Report is too short for reliable checking. Manual review required.",
            min(confidence, 45),
            metrics,
        )
    if relevance < 20:
        return (
            "UNVERIFIED",
            "Local rule check: Low software relevance score. Manual review required.",
            min(confidence, 50),
            metrics,
        )
    if section_count < 2:
        return (
            "UNVERIFIED",
            "Local rule check: Insufficient expected/actual/steps evidence. Manual review required.",
            min(confidence, 60),
            metrics,
        )
    return (
        "COHERENT",
        "Local rule check passed. No contradictions or anomalies detected locally.",
        confidence,
        metrics,
    )


def verify_semantic_coherence(bug_report: str, use_gemini=False):
    text = (bug_report or "").strip()
    if not text:
        empty_metrics = {
            "relevance": 0.0,
            "similarity": None,
            "contradictions": [],
            "matched_terms": [],
            "word_count": 0,
            "has_steps": False,
            "has_expected": False,
            "has_actual": False,
            "absurd_hits": 0,
            "coherence_engine": "Local Rules",
            "coherence_used_ai": False,
        }
        return "UNVERIFIED", "Local rule check: No report provided.", 50.0, empty_metrics

    confidence, metrics, absurd_hits, contradictions, words, relevance, section_count = (
        _compute_local_coherence_baseline(text)
    )

    if use_gemini and chat_model is not None:
        prompt = (
            "Strict QA gatekeeper. Check this bug report for jokes, slang, pop-culture, "
            "physically impossible claims, or internal contradictions.\n"
            f'Report:\n"""{text}"""\n'
            "Reply EXACTLY:\n"
            "VERDICT: COHERENT or CONTRADICTORY\n"
            "REASON: <brief quote if contradictory, or 'Valid technical defect report'>"
        )
        try:
            raw = _call_gemini_fast(prompt, max_tokens=90)
            upper_res = raw.upper()
            verdict = "CONTRADICTORY" if "CONTRADICTORY" in upper_res else "COHERENT"
            reason = "Valid technical defect report."
            for line in raw.splitlines():
                if "REASON:" in line.upper():
                    reason = line.split(":", 1)[-1].replace("**", "").strip()
                    break
            metrics["coherence_engine"] = "AI is used"
            metrics["coherence_used_ai"] = True
            return verdict, f"AI is used: {reason}", max(confidence, 85), metrics
        except Exception as exc:
            metrics["gemini_error"] = f"{type(exc).__name__}: {exc}"

    return _evaluate_local_coherence_verdict(
        confidence, metrics, absurd_hits, contradictions, words, relevance, section_count
    )


def _run_unified_gemini_check(bug_report: str, prd_text: str, coh_confidence: float, coh_metrics: dict):
    """Run both Coherence and PRD verification in ONE single Gemini request for 2x lower latency."""
    prd_context = extract_relevant_prd_context(bug_report, prd_text, max_chars=1200)
    prompt = (
        "Strict QA Lead. Perform TWO checks on the Bug Report and PRD.\n"
        "Check 1 (Coherence): Output CONTRADICTORY if the report contains jokes, slang, absurd/impossible claims, or internal contradictions; else COHERENT.\n"
        "Check 2 (PRD): Output FOLLOWED if Expected Behavior aligns with the PRD scope (a real bug failing a valid PRD requirement is FOLLOWED); else NOT_FOLLOWED.\n\n"
        "Reply in EXACT 4-line format:\n"
        "COHERENCE_VERDICT: COHERENT or CONTRADICTORY\n"
        "COHERENCE_REASON: <one concise sentence>\n"
        "PRD_STATUS: FOLLOWED or NOT_FOLLOWED\n"
        "PRD_EXPLANATION: <one concise sentence quoting PRD>\n\n"
        f"PRD:\n{prd_context}\n\n"
        f"BUG REPORT:\n{bug_report}"
    )
    raw = _call_gemini_fast(prompt, max_tokens=140)

    coherence_status = "COHERENT"
    coherence_reason = "Valid technical defect report."
    prd_status = "NOT FOLLOWED"
    prd_explanation = ""

    for line in raw.splitlines():
        upper_line = line.upper().strip()
        if upper_line.startswith("COHERENCE_VERDICT:"):
            val = line.split(":", 1)[-1].upper()
            coherence_status = "CONTRADICTORY" if "CONTRADICTORY" in val else "COHERENT"
        elif upper_line.startswith("COHERENCE_REASON:"):
            coherence_reason = line.split(":", 1)[-1].replace("**", "").strip()
        elif upper_line.startswith("PRD_STATUS:"):
            val = line.split(":", 1)[-1].upper()
            prd_status = "FOLLOWED" if ("NOT_FOLLOWED" not in val and "FOLLOWED" in val) else "NOT FOLLOWED"
        elif upper_line.startswith("PRD_EXPLANATION:"):
            prd_explanation = line.split(":", 1)[-1].replace("**", "").strip()

    if not prd_explanation:
        prd_explanation = raw.strip()

    coh_metrics["coherence_engine"] = "AI is used"
    coh_metrics["coherence_used_ai"] = True

    return (
        coherence_status,
        f"AI is used: {coherence_reason}",
        max(coh_confidence, 85),
        prd_status,
        f"AI is used: {prd_explanation}",
    )


def run_combined_coherence_and_prd(
    bug_report: str,
    prd_text: str,
    use_gemini=False,
    prd_use_gemini=True,
):
    clean_report = (bug_report or "").strip()
    has_prd = bool(prd_text and prd_text.strip())

    coherence_used_ai = False
    prd_used_ai = False

    # Fast unified single-call Gemini path when both Coherence and PRD use Gemini
    if use_gemini and prd_use_gemini and chat_model is not None and has_prd and clean_report:
        coh_conf, coh_metrics, absurd_hits, contradictions, words, relevance, section_count = (
            _compute_local_coherence_baseline(clean_report)
        )
        try:
            (
                coherence_status,
                coherence_reason,
                coh_conf,
                prd_status,
                prd_explanation,
            ) = _run_unified_gemini_check(clean_report, prd_text, coh_conf, coh_metrics)
            coherence_used_ai = True
            prd_used_ai = True
            coherence_engine_label = "AI is used"
            prd_engine_label = "AI is used"
        except Exception as exc:
            coh_metrics["gemini_error"] = f"{type(exc).__name__}: {exc}"
            coherence_status, coherence_reason, coh_conf, coh_metrics = _evaluate_local_coherence_verdict(
                coh_conf, coh_metrics, absurd_hits, contradictions, words, relevance, section_count
            )
            coherence_engine_label = "Local Fallback"
            prd_status, prd_explanation, _, _ = verify_prd_local(clean_report, prd_text)
            prd_explanation = f"Gemini error ({type(exc).__name__}); {prd_explanation}"
            prd_engine_label = "Local Fallback"
    else:
        coherence_status, coherence_reason, coh_conf, coh_metrics = verify_semantic_coherence(
            clean_report, use_gemini=use_gemini
        )
        coherence_used_ai = bool(coh_metrics.get("coherence_used_ai", False))
        coherence_engine_label = "AI is used" if coherence_used_ai else "Local Rules"

        if not has_prd:
            prd_status = "NOT FOLLOWED"
            prd_explanation = "No PRD document provided."
            prd_engine_label = "Local"
        elif prd_use_gemini and chat_model is not None:
            prd_context = extract_relevant_prd_context(clean_report, prd_text, max_chars=1200)
            prompt = (
                "Strict QA Lead. Compare Bug Report Expected Behavior against PRD.\n"
                "If Expected Behavior aligns with PRD scope (even if Actual fails), output FOLLOWED. "
                "If it contradicts PRD or is out of scope, output NOT_FOLLOWED.\n"
                "Reply EXACTLY:\n"
                "PRD_STATUS: FOLLOWED or NOT_FOLLOWED\n"
                "EXPLANATION: <one concise sentence quoting PRD>\n\n"
                f"PRD:\n{prd_context}\n\n"
                f"BUG REPORT:\n{clean_report}"
            )
            try:
                raw_text = _call_gemini_fast(prompt, max_tokens=100)
                prd_status = "NOT FOLLOWED"
                prd_explanation = ""
                if "PRD_STATUS:" in raw_text.upper():
                    for line in raw_text.splitlines():
                        if "PRD_STATUS:" in line.upper():
                            val = line.split(":", 1)[-1].strip().upper()
                            prd_status = (
                                "FOLLOWED"
                                if "NOT_FOLLOWED" not in val and "FOLLOWED" in val
                                else "NOT FOLLOWED"
                            )
                        elif "EXPLANATION:" in line.upper():
                            prd_explanation = line.split(":", 1)[-1].strip()
                if not prd_explanation:
                    prd_explanation = raw_text.strip()
                prd_explanation = f"AI is used: {prd_explanation}"
                prd_used_ai = True
                prd_engine_label = "AI is used"
            except Exception as exc:
                prd_status, local_exp, _, _ = verify_prd_local(clean_report, prd_text)
                prd_explanation = f"Gemini error ({type(exc).__name__}); {local_exp}"
                prd_used_ai = False
                prd_engine_label = "Local Fallback"
        else:
            prd_status, prd_explanation, _, _ = verify_prd_local(clean_report, prd_text)
            prd_used_ai = False
            prd_engine_label = "Local TF-IDF"

    coherence_passed = coherence_status == "COHERENT"
    prd_passed = prd_status == "FOLLOWED"
    both_passed = coherence_passed and prd_passed
    any_ai_used = coherence_used_ai or prd_used_ai

    final_label = (
        "BOTH PASSED"
        if both_passed
        else "NOT COHERENT OR NOT FOLLOWED THE INSTRUCTIONS"
    )

    overall_engine_note = "AI is used" if any_ai_used else "Local only (No AI used)"
    summary_message = (
        f"### Combined Check Result: **{final_label}** ({overall_engine_note})\n\n"
        f"- **Coherence Check ({coherence_engine_label}):** `{coherence_status}` ({coh_conf}% confidence) - {coherence_reason}\n"
        f"- **PRD Instruction Check ({prd_engine_label}):** `{prd_status}` - {prd_explanation}"
    )

    return {
        "both_passed": both_passed,
        "final_label": final_label,
        "coherence_status": coherence_status,
        "coherence_reason": coherence_reason,
        "coherence_confidence": coh_conf,
        "coherence_details": coh_metrics,
        "coherence_used_ai": coherence_used_ai,
        "coherence_engine_label": coherence_engine_label,
        "prd_status": prd_status,
        "prd_explanation": prd_explanation,
        "prd_used_ai": prd_used_ai,
        "prd_engine_label": prd_engine_label,
        "any_ai_used": any_ai_used,
        "summary_message": summary_message,
    }


def generate_ai_response(
    user_question, bug_report_context, prediction_status, guideline_text="", stream=True
):
    if not bug_report_context.strip():
        return "I do not have a bug report to look at yet."
    prompt = (
        f"Date: {datetime.now().strftime('%Y-%m-%d')}\n"
        f"Status: {prediction_status}\n"
        f'Raw Report:\n"""{bug_report_context}"""\n'
        f"Task: {user_question}\n"
        "Ensure components: Severity, Routing, Steps, Root Cause."
    )

    try:
        if chat_model is None:
            raise RuntimeError("Gemini unavailable or API key not configured.")
        resp = chat_model.generate_content(
            prompt,
            stream=stream,
            generation_config=genai.types.GenerationConfig(
                temperature=0.2, max_output_tokens=1024
            ),
            request_options={"timeout": 20.0},
        )
        if not stream:
            return f"**Engine: AI is used**\n\n{resp.text}"
        return resp
    except Exception as e:
        local_route = predict_component_local(bug_report_context)
        fallback = (
            f"### [Local Fallback - Semantic AI Offline]\n\n"
            f"**Assigned Routing Component:** `{local_route}`\n"
            f"**Validation Status:** {prediction_status}\n\n"
            f"#### Raw Description:\n{bug_report_context}\n\n"
            f"> Note: Gemini API unavailable ({type(e).__name__}: {e}). Structural data preserved using local rules."
        )
        return fallback


def export_to_external_system(
    custom_title,
    custom_desc,
    prediction,
    confidence,
    coherence_status,
    github_repo,
    access_token,
    user_info,
):
    val_text = (
        f"### Automated Triage Validation\n"
        f"- **Phase 1 (Structural):** `{prediction}` ({confidence}% confidence)\n"
    )
    if coherence_status and coherence_status != "PENDING":
        val_text += f"- **Phase 2 (Coherence & PRD):** `{coherence_status}`\n"
    signature = (
        f"\n\n---\n*Reported via BugTriage-NLP by **{user_info.get('name', 'Unknown')}** "
        f"({user_info.get('email', '')})*"
    )
    issue_body = val_text + "\n---\n\n" + custom_desc + signature

    if not access_token or not github_repo:
        return False, "Missing token or Repo name."
    url = f"https://api.github.com/repos/{github_repo}/issues"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/vnd.github+json",
    }

    try:
        resp = requests.post(
            url,
            headers=headers,
            json={
                "title": custom_title,
                "body": issue_body,
                "labels": ["bug", "triage-validated"],
            },
            timeout=10,
        )
        if resp.status_code in (200, 201):
            return True, f"Ticket successfully exported to: {resp.json().get('html_url', '')}"
        return False, f"GitHub API Error ({resp.status_code}): {resp.text}"
    except Exception as e:
        return False, f"Connection error: {e}"


def start_new_chat(preserve_draft=""):
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.draft_report = preserve_draft
    st.session_state.prd_text = ""
    for key in [
        "current_report",
        "prediction",
        "confidence",
        "coherence_status",
        "coherence_reason",
        "combined_verdict",
        "combined_details",
        "phase1_ms",
        "phase2_ms",
        "duplicates",
        "coherence_confidence",
        "coherence_details",
    ]:
        if key in st.session_state:
            del st.session_state[key]


# ---------------------------------------------------------
# UI RENDERING (REDESIGNED, ZERO EMOJIS)
# ---------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "prd_text" not in st.session_state:
    st.session_state.prd_text = ""

with st.sidebar:
    if st.button("New Triage Session", use_container_width=True, type="primary"):
        start_new_chat()
        st.rerun()

    st.divider()
    handle_oauth_login()
    st.divider()

    st.markdown("### Reference PRD")
    if st.session_state.get("prd_text"):
        prd_words = len(st.session_state.prd_text.split())
        st.caption(f"Loaded ({prd_words} words)")
        if st.button("Clear Active PRD", key="sidebar_clear_prd", use_container_width=True):
            st.session_state.prd_text = ""
            st.rerun()
    else:
        st.caption("No PRD loaded.")

    st.divider()
    if st.session_state.user is not None:
        st.markdown("### Session History")
        if db is not None:
            user_email = st.session_state.user["email"]
            sessions = list(
                db.sessions.find(
                    {"user_email": user_email},
                    {"session_id": 1, "title": 1, "timestamp": 1, "_id": 0},
                ).sort("timestamp", -1)
            )
            if sessions:
                with st.container(height=360):
                    for doc in sessions:
                        sid = doc["session_id"]
                        label = f"{doc.get('title', 'Report')} ({str(doc.get('timestamp', '')).split()[0]})"
                        if st.button(label, key=f"hist_{sid}", use_container_width=True):
                            sess_data = db.sessions.find_one({"session_id": sid}) or {}
                            saved_coh = sess_data.get("coherence_status", "PENDING")
                            restored_verdict = (
                                saved_coh
                                if saved_coh
                                in (
                                    "BOTH PASSED",
                                    "NOT COHERENT OR NOT FOLLOWED THE INSTRUCTIONS",
                                )
                                else ""
                            )
                            st.session_state.update(
                                {
                                    "session_id": sid,
                                    "current_report": sess_data.get("bug_report", ""),
                                    "prediction": sess_data.get("prediction", ""),
                                    "confidence": sess_data.get("confidence", 0.0),
                                    "coherence_status": saved_coh,
                                    "coherence_reason": sess_data.get("coherence_reason", ""),
                                    "combined_verdict": restored_verdict,
                                    "combined_details": None,
                                    "coherence_details": None,
                                    "phase1_ms": sess_data.get("phase1_ms", 0),
                                    "phase2_ms": sess_data.get("phase2_ms", 0),
                                }
                            )
                            msgs = list(
                                db.chat_history.find({"session_id": sid}).sort("timestamp", 1)
                            )
                            st.session_state.messages = [
                                {"role": m["role"], "content": m["content"]} for m in msgs
                            ]
                            st.rerun()
            else:
                st.caption("No saved sessions for this account yet.")
        else:
            st.caption("Database offline - history unavailable.")
    else:
        st.info("Sign in above to view saved session history.")

# Top Header Banner
gemini_pill = (
    render_pill(f"Gemini Ready ({chat_model_name.replace('models/', '')})", "pill-ai")
    if gemini_available
    else render_pill("Gemini Offline (Local Mode Active)", "pill-local")
)
db_pill = (
    render_pill("Database Connected", "pill-pass")
    if db is not None
    else render_pill("Database Offline", "pill-warn")
)
st.markdown(
    f"""
    <div class="hero-header">
        <div class="hero-title">BugTriage-NLP</div>
        <div class="hero-subtitle">Automated Defect Report Validation, Coherence Verification, and PRD Alignment Console</div>
        <div class="pill-row">
            {gemini_pill}
            {db_pill}
            {render_pill("Local ML + Optional AI Gemini", "pill-neutral")}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_workspace, tab_dashboard = st.tabs(["Triage Workspace", "QA Manager Dashboard"])

with tab_workspace:
    has_active_report = "current_report" in st.session_state and bool(
        st.session_state.current_report.strip()
    )

    # --- STEP 1: REFERENCE PRD DOCUMENT ---
    if not has_active_report:
        with st.container(border=True):
            st.markdown('<div class="phase-title">Step 1 - Reference Requirements (PRD)</div>', unsafe_allow_html=True)
            if not st.session_state.get("prd_text"):
                st.info(
                    "Upload a reference PRD document (PDF, DOCX, or TXT) to unlock defect report validation."
                )
                uploaded_prd = st.file_uploader(
                    "Upload PRD (PDF, Word, TXT)",
                    type=["pdf", "docx", "txt"],
                    label_visibility="collapsed",
                )
                if uploaded_prd:
                    st.session_state.prd_text = extract_text_from_file(uploaded_prd)
                    if st.session_state.prd_text:
                        st.success("Requirements document loaded.")
                        st.rerun()
                st.stop()
            else:
                col_prd1, col_prd2 = st.columns([4, 1])
                with col_prd1:
                    prd_len = len(st.session_state.prd_text.split())
                    st.success(f"Reference PRD loaded ({prd_len} words). Ready for Phase 2 alignment checks.")
                with col_prd2:
                    if st.button("Clear PRD", key="step1_clear_prd", use_container_width=True):
                        st.session_state.prd_text = ""
                        st.rerun()

    # --- STEP 2: DEFECT REPORT INPUT OR ACTIVE PIPELINE ---
    if not has_active_report:
        with st.container(border=True):
            st.markdown('<div class="phase-title">Step 2 - Defect Report Input</div>', unsafe_allow_html=True)
            st.write("Enter or select a defect report below to run Phase 1 structural validation.")
            default_text = st.session_state.get("draft_report", "")
            if sample_df is not None and not sample_df.empty and len(sample_df.columns) >= 1:
                opts = ["-- Type manually --"] + [
                    f"Ticket #{i+1}: {r[sample_df.columns[0]]}"
                    for i, r in sample_df.iterrows()
                ]
                sel = st.selectbox("Load sample ticket:", opts)
                if sel != "-- Type manually --":
                    match = re.search(r"#(\d+):", sel)
                    if match:
                        idx = int(match.group(1)) - 1
                        if 0 <= idx < len(sample_df):
                            default_text = str(sample_df.iloc[idx][sample_df.columns[-1]])

            user_input = st.text_area(
                "Defect Description",
                value=default_text,
                height=165,
                placeholder="Include Steps to Reproduce, Expected Result, and Actual Result...",
                label_visibility="collapsed",
            )

            if st.button("Analyze Defect Report", use_container_width=True, type="primary"):
                if user_input.strip():
                    t0 = time.time()
                    clean_input = user_input.strip()
                    final_prediction, valid_conf = evaluate_phase1_structure(clean_input)
                    t1 = time.time()

                    st.session_state.update(
                        {
                            "current_report": clean_input,
                            "prediction": final_prediction,
                            "confidence": valid_conf,
                            "coherence_status": "PENDING",
                            "combined_verdict": "",
                            "combined_details": None,
                            "coherence_details": None,
                            "phase1_ms": int((t1 - t0) * 1000),
                            "duplicates": check_for_duplicates(
                                clean_input, st.session_state.session_id
                            ),
                        }
                    )
                    email = (
                        st.session_state.user["email"]
                        if st.session_state.user
                        else "anonymous"
                    )
                    create_session(
                        st.session_state.session_id,
                        email,
                        clean_input,
                        final_prediction,
                        valid_conf,
                        p1_ms=st.session_state.phase1_ms,
                    )
                    st.rerun()
                else:
                    st.warning("Enter a defect description before analyzing.")
    else:
        with st.expander("Active Defect Report Context", expanded=True):
            st.write(st.session_state.current_report)

        if not st.session_state.get("prd_text"):
            st.info("Upload a reference PRD document to run Coherence and PRD verification.")
            uploaded_prd_loaded = st.file_uploader(
                "Upload PRD for Combined Check",
                type=["pdf", "docx", "txt"],
                key="prd_uploader_active",
                label_visibility="collapsed",
            )
            if uploaded_prd_loaded:
                st.session_state.prd_text = extract_text_from_file(uploaded_prd_loaded)
                if st.session_state.prd_text:
                    st.rerun()
        else:
            p_col1, p_col2 = st.columns([4, 1])
            with p_col1:
                prd_len = len(st.session_state.prd_text.split())
                st.success(f"Reference PRD active ({prd_len} words).")
            with p_col2:
                if st.button("Clear PRD", key="active_clear_prd", use_container_width=True):
                    st.session_state.prd_text = ""
                    st.rerun()

        if st.session_state.get("duplicates"):
            st.warning(
                f"Potential Duplicates Found: Similarity >85% with {len(st.session_state.duplicates)} past report(s)."
            )
            for dup in st.session_state.duplicates:
                st.caption(f"- {dup['title']} ({dup['score']}%)")

        # 3-Column Validation Pipeline
        col1, col2, col3 = st.columns([1.05, 1.45, 1.0])

        with col1:
            with st.container(border=True):
                st.markdown('<div class="phase-title">Phase 1 - Structural Check</div>', unsafe_allow_html=True)
                p1_ms = st.session_state.get("phase1_ms", 0)
                st.caption(f"Execution: Local ML | Latency: {p1_ms} ms")

                if st.session_state.prediction == "Valid":
                    st.success(f"Valid Structure ({st.session_state.confidence}%)")
                else:
                    st.error(f"Missing Details ({st.session_state.confidence}%)")

                if st.button("Re-run Phase 1", use_container_width=True):
                    with st.spinner("Re-evaluating structural integrity..."):
                        t0 = time.time()
                        final_prediction, valid_conf = evaluate_phase1_structure(
                            st.session_state.current_report
                        )
                        t1 = time.time()
                        st.session_state.update(
                            {
                                "prediction": final_prediction,
                                "confidence": valid_conf,
                                "phase1_ms": int((t1 - t0) * 1000),
                            }
                        )
                        email = (
                            st.session_state.user["email"]
                            if st.session_state.user
                            else "anonymous"
                        )
                        create_session(
                            st.session_state.session_id,
                            email,
                            st.session_state.current_report,
                            final_prediction,
                            valid_conf,
                            coherence_status=st.session_state.get("coherence_status", "PENDING"),
                            coherence_reason=st.session_state.get("coherence_reason", ""),
                            p1_ms=st.session_state.phase1_ms,
                            p2_ms=st.session_state.get("phase2_ms", 0),
                        )
                        st.rerun()

        if st.session_state.prediction == "Missing_Details":
            with col2:
                with st.container(border=True):
                    st.markdown('<div class="phase-title">Phase 2 - Coherence & PRD</div>', unsafe_allow_html=True)
                    st.warning("Skipped (Blocked by Phase 1)")
                    st.write("Add clear Steps, Expected Result, and Actual Result to proceed.")
                    if st.button("Revise and Resubmit", type="primary", use_container_width=True):
                        start_new_chat(preserve_draft=st.session_state.current_report)
                        st.rerun()
        else:
            with col2:
                with st.container(border=True):
                    st.markdown('<div class="phase-title">Phase 2 - Coherence & PRD</div>', unsafe_allow_html=True)
                    p2_ms = st.session_state.get("phase2_ms", 0)
                    st.caption(f"Latency: {p2_ms} ms" if p2_ms else "Ready to run")

                    mode_options = (
                        [
                            "Local (Fastest)",
                            "Hybrid (Local Coherence + AI PRD)",
                            "AI Gemini (Unified Single Call)",
                        ]
                        if gemini_available
                        else ["Local (Fastest)"]
                    )
                    default_mode_idx = 1 if gemini_available else 0
                    selected_mode = st.radio(
                        "Verification Engine",
                        mode_options,
                        index=default_mode_idx,
                        help=(
                            "Local runs both checks offline in milliseconds. "
                            "Hybrid uses Local rules for Coherence and AI Gemini for PRD. "
                            "AI Gemini runs both checks in one combined API call."
                        ),
                    )

                    use_gemini_coherence = selected_mode == "AI Gemini (Unified Single Call)"
                    use_gemini_prd = selected_mode in (
                        "Hybrid (Local Coherence + AI PRD)",
                        "AI Gemini (Unified Single Call)",
                    )

                    has_prd_loaded = bool(st.session_state.get("prd_text", "").strip())
                    btn_label = (
                        "Run Coherence & PRD Check"
                        if not st.session_state.get("combined_verdict")
                        else "Re-run Coherence & PRD Check"
                    )

                    if st.button(
                        btn_label,
                        type="primary",
                        use_container_width=True,
                        disabled=not has_prd_loaded,
                    ):
                        with st.spinner("Running coherence and PRD verification..."):
                            t0 = time.time()
                            result = run_combined_coherence_and_prd(
                                st.session_state.current_report,
                                st.session_state.prd_text,
                                use_gemini=use_gemini_coherence,
                                prd_use_gemini=use_gemini_prd,
                            )
                            t1 = time.time()
                            st.session_state.update(
                                {
                                    "combined_verdict": result["final_label"],
                                    "combined_details": result,
                                    "coherence_status": result["coherence_status"],
                                    "coherence_reason": result["coherence_reason"],
                                    "coherence_confidence": result["coherence_confidence"],
                                    "coherence_details": result["coherence_details"],
                                    "phase2_ms": int((t1 - t0) * 1000),
                                }
                            )
                            st.session_state.messages.append(
                                {"role": "assistant", "content": result["summary_message"]}
                            )
                            save_message(
                                st.session_state.session_id,
                                "assistant",
                                result["summary_message"],
                            )
                            create_session(
                                st.session_state.session_id,
                                st.session_state.user["email"]
                                if st.session_state.user
                                else "anonymous",
                                st.session_state.current_report,
                                st.session_state.prediction,
                                st.session_state.confidence,
                                result["final_label"],
                                result["summary_message"],
                                st.session_state.phase1_ms,
                                st.session_state.phase2_ms,
                            )
                            st.rerun()

                    verdict_label = st.session_state.get("combined_verdict", "")
                    details_obj = st.session_state.get("combined_details") or {}

                    if verdict_label == "BOTH PASSED":
                        ai_suffix = " (AI is used)" if details_obj.get("any_ai_used") else " (Local only)"
                        st.success(f"BOTH PASSED{ai_suffix}")
                    elif verdict_label == "NOT COHERENT OR NOT FOLLOWED THE INSTRUCTIONS":
                        ai_suffix = " (AI is used)" if details_obj.get("any_ai_used") else " (Local only)"
                        st.error(f"NOT COHERENT OR NOT FOLLOWED THE INSTRUCTIONS{ai_suffix}")
                    else:
                        st.info("Awaiting Coherence & PRD Check")

                    if details_obj:
                        render_result_card(
                            title=f"Coherence ({details_obj.get('coherence_confidence', 0)}%)",
                            status_text=details_obj.get("coherence_status", "PENDING"),
                            engine_text=details_obj.get("coherence_engine_label", "Local Rules"),
                            used_ai=bool(details_obj.get("coherence_used_ai")),
                            body_text=details_obj.get("coherence_reason", ""),
                            status_ok=details_obj.get("coherence_status") == "COHERENT",
                        )
                        render_result_card(
                            title="PRD Alignment",
                            status_text=details_obj.get("prd_status", "PENDING"),
                            engine_text=details_obj.get("prd_engine_label", "Local"),
                            used_ai=bool(details_obj.get("prd_used_ai")),
                            body_text=details_obj.get("prd_explanation", ""),
                            status_ok=details_obj.get("prd_status") == "FOLLOWED",
                        )
                    elif st.session_state.get("coherence_reason"):
                        saved_reason = st.session_state.get("coherence_reason", "")
                        used_ai_restored = "AI is used" in saved_reason
                        render_result_card(
                            title="Saved Phase 2 Result",
                            status_text=st.session_state.get("coherence_status", "PENDING"),
                            engine_text="AI is used" if used_ai_restored else "Local",
                            used_ai=used_ai_restored,
                            body_text=saved_reason,
                            status_ok=verdict_label == "BOTH PASSED",
                        )

                    if st.session_state.get("coherence_details"):
                        with st.expander("Local Coherence Metrics"):
                            details = st.session_state.coherence_details
                            m1, m2 = st.columns(2)
                            m1.metric("Software relevance", f"{details.get('relevance', 0)}%")
                            sim = details.get("similarity")
                            m2.metric(
                                "Sentence similarity",
                                "N/A" if sim is None else f"{sim}%",
                            )
                            st.caption(
                                "Matched terms: "
                                + (", ".join(details.get("matched_terms", [])) or "None")
                            )

        with col3:
            with st.container(border=True):
                st.markdown('<div class="phase-title">Phase 3 - External Export</div>', unsafe_allow_html=True)
                if st.session_state.user:
                    target_repo = st.text_input("Target Repo", placeholder="owner/repo")
                    first_line = st.session_state.current_report.splitlines()[0][:65]
                    custom_title = st.text_input(
                        "Issue Title", value=f"[BugTriage] {first_line}"
                    )
                    latest_ai = next(
                        (
                            m["content"]
                            for m in reversed(st.session_state.messages)
                            if m["role"] == "assistant"
                        ),
                        f"#### Raw Report\n{st.session_state.current_report}",
                    )
                    custom_desc = st.text_area(
                        "Issue Description", value=latest_ai, height=110
                    )

                    if st.button("Export to GitHub", type="primary", use_container_width=True):
                        with st.spinner("Exporting..."):
                            success, msg = export_to_external_system(
                                custom_title,
                                custom_desc,
                                st.session_state.prediction,
                                st.session_state.confidence,
                                st.session_state.get("combined_verdict")
                                or st.session_state.coherence_status,
                                target_repo,
                                st.session_state.user["access_token"],
                                st.session_state.user,
                            )
                            if success:
                                st.success(msg)
                            else:
                                st.error(msg)
                else:
                    st.info("Sign in with GitHub in the sidebar to export tickets.")

        st.divider()
        st.markdown("### Triage Assistant")
        if st.button("Standardize and Route Report", use_container_width=True):
            msg = "Standardize this bug report. Identify Severity, Component Routing, and Root Cause."
            st.session_state.messages.append({"role": "user", "content": msg})
            save_message(st.session_state.session_id, "user", msg)

            resp = generate_ai_response(
                msg,
                st.session_state.current_report,
                st.session_state.prediction,
                stream=True,
            )
            if isinstance(resp, str):
                st.session_state.messages.append({"role": "assistant", "content": resp})
                save_message(st.session_state.session_id, "assistant", resp)
            else:
                def stream_gen():
                    header = "**Engine: AI is used**\n\n"
                    yield header
                    full = header
                    for chunk in resp:
                        if chunk.text:
                            full += chunk.text
                            yield chunk.text
                    save_message(st.session_state.session_id, "assistant", full)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": full}
                    )

                st.write_stream(stream_gen)
            st.rerun()

        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

with tab_dashboard:
    st.header("System Analytics & Research Data")

    if st.session_state.user is None:
        st.warning("Please sign in with GitHub to view your analytics and performance logs.")
    elif db is not None:
        user_email = st.session_state.user["email"]
        total = db.sessions.count_documents({"user_email": user_email})

        if total > 0:
            v_count = db.sessions.count_documents(
                {"user_email": user_email, "prediction": "Valid"}
            )
            agg_pipeline = [
                {"$match": {"user_email": user_email}},
                {
                    "$group": {
                        "_id": None,
                        "avg_p1": {"$avg": "$phase1_ms"},
                        "avg_p2": {"$avg": "$phase2_ms"},
                    }
                },
            ]
            agg_cursor = list(db.sessions.aggregate(agg_pipeline))
            avg_p1_val = agg_cursor[0]["avg_p1"] if agg_cursor else None
            avg_p2_val = agg_cursor[0]["avg_p2"] if agg_cursor else None
            avg_p1_display = round(avg_p1_val, 2) if avg_p1_val is not None else 0
            avg_p2_display = round(avg_p2_val, 2) if avg_p2_val is not None else 0

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Reports Processed", total)
            m_col2.metric("Valid Structure Rate", f"{round((v_count / total) * 100, 1)}%")
            m_col3.metric("Avg Phase 1 Speed", f"{avg_p1_display} ms")
            m_col4.metric("Avg Phase 2 Speed", f"{avg_p2_display} ms")

            st.subheader("Performance Logs")
            logs_df = pd.DataFrame(
                list(
                    db.sessions.find(
                        {"user_email": user_email},
                        {
                            "session_id": 1,
                            "prediction": 1,
                            "coherence_status": 1,
                            "phase1_ms": 1,
                            "phase2_ms": 1,
                            "timestamp": 1,
                            "_id": 0,
                        },
                    )
                )
            )
            st.dataframe(logs_df, use_container_width=True)
        else:
            st.info("No data available yet. Process defect reports to generate analytics.")
    else:
        st.error("Database connection required for the Dashboard.")
