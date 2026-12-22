import os
import re
import uuid
import hmac
import hashlib
import secrets
import threading
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone, timedelta
from functools import wraps

import boto3
import psycopg
from psycopg.rows import dict_row
from botocore.config import Config
import pymupdf as fitz
from docx import Document

from flask import Flask, jsonify, request, g
from flask_cors import CORS

from summarise_ai import summarise_document
from document_chat_ai import analyse_question


# ==================================================
# CONFIGURATION
# ==================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

FRONTEND_ORIGIN = os.getenv(
    "FRONTEND_ORIGIN",
    "https://lucid-steel-tau.vercel.app"
).rstrip("/")

CORS(
    app,
    resources={
        r"/*": {
            "origins": [FRONTEND_ORIGIN],
            "allow_headers": ["Content-Type", "Authorization", "X-Guest-ID"],
            "methods": ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        }
    },
)

DATABASE_URL = os.getenv("DATABASE_URL")
BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "lucid-documents")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
PBKDF2_ITERATIONS = 310_000
TOKEN_LIFETIME_DAYS = 30
ALLOWED_EXTENSIONS = {".pdf", ".docx"}

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL environment variable is missing.")

required_storage_vars = [
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ENDPOINT_URL_S3",
    "AWS_REGION",
]
missing_storage_vars = [key for key in required_storage_vars if not os.getenv(key)]
if missing_storage_vars:
    raise RuntimeError(
        "Missing Neon Storage environment variables: "
        + ", ".join(missing_storage_vars)
    )

s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["AWS_ENDPOINT_URL_S3"],
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name=os.environ["AWS_REGION"],
    config=Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
    ),
)

active_processes = {}
process_lock = threading.Lock()


def db_connect():
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def token_digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ==================================================
# PASSWORDS AND AUTHENTICATION
# ==================================================

def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return salt.hex(), digest.hex()


def verify_password(password, salt_hex, expected_hex):
    try:
        salt = bytes.fromhex(salt_hex)
        _, actual = hash_password(password, salt)
        return hmac.compare_digest(actual, expected_hex)
    except (ValueError, TypeError):
        return False


def issue_token(user_id):
    token = secrets.token_urlsafe(40)
    expires_at = datetime.now(timezone.utc) + timedelta(days=TOKEN_LIFETIME_DAYS)

    with db_connect() as conn:
        conn.execute(
            """
            INSERT INTO public.lucid_tokens (token_hash, user_id, expires_at)
            VALUES (%s, %s, %s)
            """,
            (token_digest(token), user_id, expires_at),
        )

    return token


def get_identity():
    auth_header = request.headers.get("Authorization", "")

    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        if token:
            with db_connect() as conn:
                row = conn.execute(
                    """
                    SELECT user_id
                    FROM public.lucid_tokens
                    WHERE token_hash = %s AND expires_at > NOW()
                    """,
                    (token_digest(token),),
                ).fetchone()

            if row:
                return {
                    "kind": "user",
                    "id": str(row["user_id"]),
                    "token": token,
                }

    guest_id = request.headers.get("X-Guest-ID", "").strip()
    try:
        guest_id = str(uuid.UUID(guest_id))
    except (ValueError, TypeError, AttributeError):
        return None

    return {"kind": "guest", "id": guest_id, "token": None}


@app.before_request
def attach_identity():
    # OPTIONS requests must pass through CORS without authentication.
    if request.method == "OPTIONS":
        g.identity = None
        return
    g.identity = get_identity()


def require_identity(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not getattr(g, "identity", None):
            return jsonify({
                "success": False,
                "error": "Please sign in or refresh your guest session.",
            }), 401
        return fn(*args, **kwargs)
    return wrapper


def owned_session(session_id, identity=None):
    identity = identity or g.identity
    if not valid_uuid(session_id):
        return None

    with db_connect() as conn:
        return conn.execute(
            """
            SELECT id, owner_type, owner_id, title, created_at
            FROM public.lucid_sessions
            WHERE id = %s AND owner_type = %s AND owner_id = %s
            """,
            (session_id, identity["kind"], identity["id"]),
        ).fetchone()


# ==================================================
# GUEST QUOTA
# ==================================================

def is_guest_limit_used(identity=None):
    identity = identity or g.identity
    with db_connect() as conn:
        row = conn.execute(
            """
            SELECT used
            FROM public.lucid_guest_usage
            WHERE guest_id = %s
            """,
            (identity["id"],),
        ).fetchone()
    return bool(row and row["used"])


def mark_guest_limit_used(identity=None):
    identity = identity or g.identity
    with db_connect() as conn:
        conn.execute(
            """
            INSERT INTO public.lucid_guest_usage (guest_id, used, used_at)
            VALUES (%s, TRUE, NOW())
            ON CONFLICT (guest_id)
            DO UPDATE SET used = TRUE, used_at = NOW()
            """,
            (identity["id"],),
        )


@app.route("/guest/status", methods=["GET"])
@require_identity
def guest_status():
    if g.identity["kind"] != "guest":
        return jsonify({"success": False, "error": "Guest account required"}), 403

    return jsonify({"success": True, "limit_used": is_guest_limit_used()})


@app.route("/guest/cleanup", methods=["POST"])
@require_identity
def cleanup_guest():
    if g.identity["kind"] != "guest":
        return jsonify({
            "success": False,
            "error": "This endpoint is for guest sessions only.",
        }), 403

    identity = g.identity
    with db_connect() as conn:
        rows = conn.execute(
            """
            SELECT d.storage_key
            FROM public.lucid_documents d
            JOIN public.lucid_sessions s ON s.id = d.session_id
            WHERE s.owner_type = 'guest' AND s.owner_id = %s
            """,
            (identity["id"],),
        ).fetchall()

        conn.execute(
            "DELETE FROM public.lucid_sessions WHERE owner_type = 'guest' AND owner_id = %s",
            (identity["id"],),
        )
        conn.execute(
            "DELETE FROM public.lucid_guest_usage WHERE guest_id = %s",
            (identity["id"],),
        )

    for row in rows:
        try:
            s3.delete_object(Bucket=BUCKET_NAME, Key=row["storage_key"])
        except Exception:
            app.logger.exception("Could not delete guest object %s", row["storage_key"])

    return jsonify({"success": True, "message": "Temporary guest data deleted."})


# ==================================================
# SESSION HELPERS
# ==================================================

def valid_uuid(value):
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def session_summary(session_id, identity=None):
    identity = identity or g.identity
    session = owned_session(session_id, identity)
    if not session:
        raise FileNotFoundError("Session not found")

    with db_connect() as conn:
        docs = conn.execute(
            """
            SELECT id, original_name, pages
            FROM public.lucid_documents
            WHERE session_id = %s
            ORDER BY uploaded_at ASC
            """,
            (session_id,),
        ).fetchall()

    return {
        "id": str(session["id"]),
        "title": session["title"],
        "created_at": session["created_at"].isoformat(),
        "documents": [
            {
                "id": str(doc["id"]),
                "name": doc["original_name"],
                "pages": doc["pages"],
            }
            for doc in docs
        ],
    }


def create_session(identity=None):
    identity = identity or g.identity
    session_id = str(uuid.uuid4())
    with db_connect() as conn:
        conn.execute(
            """
            INSERT INTO public.lucid_sessions (id, owner_type, owner_id, title)
            VALUES (%s, %s, %s, 'New Chat')
            """,
            (session_id, identity["kind"], identity["id"]),
        )
    return session_summary(session_id, identity)


def list_owner_sessions(identity=None):
    identity = identity or g.identity
    with db_connect() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.created_at
            FROM public.lucid_sessions s
            WHERE s.owner_type = %s
              AND s.owner_id = %s
              AND EXISTS (
                  SELECT 1 FROM public.lucid_documents d
                  WHERE d.session_id = s.id
              )
            ORDER BY s.created_at DESC
            """,
            (identity["kind"], identity["id"]),
        ).fetchall()

    result = []
    for row in rows:
        result.append(session_summary(str(row["id"]), identity))
    return result


# ==================================================
# DOCUMENT EXTRACTION AND STORAGE
# ==================================================

def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def extract_pdf_bytes(file_bytes):
    extracted_text = []
    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        page_count = len(pdf)
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text")
            if page_text.strip():
                extracted_text.append(f"\n\n[PAGE {page_number}]\n{page_text}")
    return "\n".join(extracted_text), page_count


def extract_word_bytes(file_bytes):
    document = Document(BytesIO(file_bytes))
    extracted_text = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            extracted_text.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                extracted_text.append(row_text)

    text = "\n".join(extracted_text)
    word_count = len(text.split())
    estimated_pages = max(1, (word_count + 499) // 500)
    return text, estimated_pages


def extract_document_bytes(file_bytes, filename):
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        return extract_pdf_bytes(file_bytes)
    if extension == ".docx":
        return extract_word_bytes(file_bytes)
    raise ValueError("Unsupported document format")


def storage_key_for(identity, session_id, document_id, extension):
    return (
        f"{identity['kind']}/{identity['id']}/"
        f"sessions/{session_id}/{document_id}{extension}"
    )


# ==================================================
# PROCESS CANCELLATION
# ==================================================

def is_cancelled(process_id):
    if not process_id:
        return False
    with process_lock:
        event = active_processes.get(process_id)
    return event.is_set() if event else False


@app.route("/cancel/<process_id>", methods=["POST"])
@require_identity
def cancel_process(process_id):
    with process_lock:
        event = active_processes.get(process_id)
        if event:
            event.set()
            return jsonify({"success": True, "message": "Cancellation requested"})

    return jsonify({
        "success": False,
        "message": "Process not found or already completed",
    }), 404


# ==================================================
# AUTHENTICATION ROUTES
# ==================================================

@app.route("/auth/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return jsonify({"success": False, "error": "Enter a valid email address."}), 400
    if len(password) < 8:
        return jsonify({
            "success": False,
            "error": "Password must contain at least 8 characters.",
        }), 400
    if len(password) > 128:
        return jsonify({"success": False, "error": "Password is too long."}), 400

    salt, password_hash = hash_password(password)
    user_id = str(uuid.uuid4())

    try:
        with db_connect() as conn:
            conn.execute(
                """
                INSERT INTO public.lucid_users (id, email, salt, password_hash)
                VALUES (%s, %s, %s, %s)
                """,
                (user_id, email, salt, password_hash),
            )
    except psycopg.errors.UniqueViolation:
        return jsonify({
            "success": False,
            "error": "An account with this email already exists. Please log in.",
        }), 409

    token = issue_token(user_id)
    return jsonify({
        "success": True,
        "token": token,
        "user": {"id": user_id, "email": email},
    }), 201


@app.route("/auth/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    with db_connect() as conn:
        user = conn.execute(
            """
            SELECT id, email, salt, password_hash
            FROM public.lucid_users
            WHERE email = %s
            """,
            (email,),
        ).fetchone()

    if not user or not verify_password(password, user["salt"], user["password_hash"]):
        return jsonify({
            "success": False,
            "error": "Incorrect email or password.",
        }), 401

    token = issue_token(str(user["id"]))
    return jsonify({
        "success": True,
        "token": token,
        "user": {"id": str(user["id"]), "email": user["email"]},
    })


@app.route("/auth/me", methods=["GET"])
@require_identity
def auth_me():
    if g.identity["kind"] == "guest":
        return jsonify({"success": True, "authenticated": False})

    with db_connect() as conn:
        user = conn.execute(
            """
            SELECT id, email
            FROM public.lucid_users
            WHERE id = %s
            """,
            (g.identity["id"],),
        ).fetchone()

    if not user:
        return jsonify({"success": False, "error": "Account not found."}), 401

    return jsonify({
        "success": True,
        "authenticated": True,
        "user": {"id": str(user["id"]), "email": user["email"]},
    })


@app.route("/auth/logout", methods=["POST"])
@require_identity
def logout():
    token = g.identity.get("token")
    if token:
        with db_connect() as conn:
            conn.execute(
                "DELETE FROM public.lucid_tokens WHERE token_hash = %s",
                (token_digest(token),),
            )
    return jsonify({"success": True})


# ==================================================
# HEALTH
# ==================================================

@app.route("/health", methods=["GET"])
def health():
    try:
        with db_connect() as conn:
            conn.execute("SELECT 1")
        s3.head_bucket(Bucket=BUCKET_NAME)
        return jsonify({
            "success": True,
            "status": "LUCID backend, Neon database and storage are connected",
            "model": GEMINI_MODEL,
        })
    except Exception:
        app.logger.exception("Health check failed")
        return jsonify({
            "success": False,
            "status": "Backend is running, but a service connection failed",
        }), 503


# ==================================================
# SESSION ROUTES
# ==================================================

@app.route("/sessions", methods=["GET"])
@require_identity
def list_sessions():
    return jsonify({"success": True, "sessions": list_owner_sessions()})


@app.route("/sessions", methods=["POST"])
@require_identity
def new_session():
    metadata = create_session()
    return jsonify({"success": True, "session": metadata})


@app.route("/sessions/<session_id>", methods=["GET"])
@require_identity
def get_session(session_id):
    try:
        return jsonify({
            "success": True,
            "session": session_summary(session_id),
        })
    except (FileNotFoundError, ValueError):
        return jsonify({"success": False, "error": "Session not found"}), 404


@app.route("/sessions/<session_id>", methods=["PATCH"])
@require_identity
def rename_session(session_id):
    if not owned_session(session_id):
        return jsonify({"success": False, "error": "Session not found"}), 404

    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "")).strip()

    if not title:
        return jsonify({"success": False, "error": "Chat name cannot be empty"}), 400
    if len(title) > 80:
        return jsonify({
            "success": False,
            "error": "Chat name must be 80 characters or fewer",
        }), 400

    with db_connect() as conn:
        conn.execute(
            """
            UPDATE public.lucid_sessions
            SET title = %s
            WHERE id = %s AND owner_type = %s AND owner_id = %s
            """,
            (title, session_id, g.identity["kind"], g.identity["id"]),
        )

    return jsonify({
        "success": True,
        "session": session_summary(session_id),
    })


@app.route("/sessions/<session_id>", methods=["DELETE"])
@require_identity
def delete_session(session_id):
    if not owned_session(session_id):
        return jsonify({"success": False, "error": "Session not found"}), 404

    with db_connect() as conn:
        rows = conn.execute(
            "SELECT storage_key FROM public.lucid_documents WHERE session_id = %s",
            (session_id,),
        ).fetchall()
        conn.execute(
            """
            DELETE FROM public.lucid_sessions
            WHERE id = %s AND owner_type = %s AND owner_id = %s
            """,
            (session_id, g.identity["kind"], g.identity["id"]),
        )

    for row in rows:
        try:
            s3.delete_object(Bucket=BUCKET_NAME, Key=row["storage_key"])
        except Exception:
            app.logger.exception("Could not delete stored document")

    return jsonify({"success": True, "message": "Chat and its documents deleted"})


@app.route(
    "/sessions/<session_id>/documents/<document_id>",
    methods=["DELETE"],
)
@require_identity
def delete_document(session_id, document_id):
    if not owned_session(session_id):
        return jsonify({"success": False, "error": "Session not found"}), 404

    with db_connect() as conn:
        doc = conn.execute(
            """
            SELECT d.storage_key
            FROM public.lucid_documents d
            JOIN public.lucid_sessions s ON s.id = d.session_id
            WHERE d.id = %s AND d.session_id = %s
              AND s.owner_type = %s AND s.owner_id = %s
            """,
            (document_id, session_id, g.identity["kind"], g.identity["id"]),
        ).fetchone()

    if not doc:
        return jsonify({"success": False, "error": "Document not found"}), 404

    try:
        s3.delete_object(Bucket=BUCKET_NAME, Key=doc["storage_key"])
    except Exception:
        app.logger.exception("Could not delete document from Neon Storage")
        return jsonify({
            "success": False,
            "error": "Could not delete the stored document. Please try again.",
        }), 500

    with db_connect() as conn:
        conn.execute(
            """
            DELETE FROM public.lucid_documents
            WHERE id = %s AND session_id = %s
            """,
            (document_id, session_id),
        )
        remaining = conn.execute(
            "SELECT COUNT(*) AS count FROM public.lucid_documents WHERE session_id = %s",
            (session_id,),
        ).fetchone()["count"]
        if remaining == 0:
            conn.execute(
                "UPDATE public.lucid_sessions SET title = 'New Chat' WHERE id = %s",
                (session_id,),
            )

    return jsonify({
        "success": True,
        "message": "Document deleted",
        "session": session_summary(session_id),
    })


# ==================================================
# DOCUMENT PROCESSING
# ==================================================

@app.route("/extract", methods=["POST"])
@require_identity
def process_document():
    process_id = request.form.get("process_id", "")
    session_id = request.form.get("session_id", "")
    event = threading.Event()

    if process_id:
        with process_lock:
            active_processes[process_id] = event

    uploaded_keys = []
    created_session = False
    original_title = None
    processing_succeeded = False

    try:
        incoming = [
            file for file in request.files.getlist("files")
            if file and file.filename
        ]
        action = request.form.get("action", "chat").lower()
        prompt = request.form.get("prompt", "").strip()

        if session_id:
            session = owned_session(session_id)
            if not session:
                raise FileNotFoundError("Session not found")
        else:
            if not incoming:
                raise ValueError("Upload a document first.")
            metadata = create_session()
            session_id = metadata["id"]
            created_session = True
            session = owned_session(session_id)

        original_title = session["title"]

        if g.identity["kind"] == "guest":
            if any(Path(file.filename).suffix.lower() != ".pdf" for file in incoming):
                return jsonify({
                    "success": False,
                    "error": (
                        "Guest access supports PDF files only. "
                        "Please sign in for Word documents."
                    ),
                }), 403
            if len(incoming) > 1:
                return jsonify({
                    "success": False,
                    "error": "Guest access allows one PDF at a time.",
                }), 403
            if is_guest_limit_used() and incoming:
                return jsonify({
                    "success": False,
                    "error": (
                        "Your guest processing limit has been reached. "
                        "Please sign in to upload another document."
                    ),
                }), 403

        for file in incoming:
            if not allowed_file(file.filename):
                raise ValueError(f"Unsupported file: {file.filename}")

            original_name = Path(file.filename).name
            extension = Path(original_name).suffix.lower()
            document_id = str(uuid.uuid4())
            object_key = storage_key_for(
                g.identity, session_id, document_id, extension
            )

            file_bytes = file.read()
            extracted_text, page_count = extract_document_bytes(
                file_bytes, original_name
            )
            if not extracted_text.strip():
                raise ValueError(f"No readable text found in {original_name}")

            s3.put_object(
                Bucket=BUCKET_NAME,
                Key=object_key,
                Body=file_bytes,
                ContentType=(
                    "application/pdf"
                    if extension == ".pdf"
                    else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                ),
            )
            uploaded_keys.append(object_key)

            with db_connect() as conn:
                conn.execute(
                    """
                    INSERT INTO public.lucid_documents
                        (id, session_id, original_name, storage_key, pages)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (document_id, session_id, original_name, object_key, page_count),
                )

            app.logger.info("Stored document %s (%s pages)", original_name, page_count)

        if is_cancelled(process_id):
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "Process cancelled",
            }), 409

        with db_connect() as conn:
            docs = conn.execute(
                """
                SELECT id, original_name, storage_key, pages
                FROM public.lucid_documents
                WHERE session_id = %s
                ORDER BY uploaded_at ASC
                """,
                (session_id,),
            ).fetchall()

        document_contents = []
        total_page_count = 0

        for doc in docs:
            stored = s3.get_object(
                Bucket=BUCKET_NAME,
                Key=doc["storage_key"],
            )
            file_bytes = stored["Body"].read()
            extracted_text, page_count = extract_document_bytes(
                file_bytes, doc["original_name"]
            )
            if extracted_text.strip():
                document_contents.append(
                    f"\nDOCUMENT: {doc['original_name']}\n{extracted_text}"
                )
                total_page_count += page_count

        if not document_contents:
            raise ValueError("No readable documents found in this session.")

        combined_text = "\n\n".join(document_contents)

        app.logger.info(
            "LUCID processing owner=%s:%s session=%s documents=%s pages=%s action=%s",
            g.identity["kind"],
            g.identity["id"],
            session_id,
            len(document_contents),
            total_page_count,
            action,
        )

        if original_title == "New Chat" and docs:
            with db_connect() as conn:
                conn.execute(
                    "UPDATE public.lucid_sessions SET title = %s WHERE id = %s",
                    (docs[0]["original_name"], session_id),
                )

        if is_cancelled(process_id):
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "Process cancelled",
            }), 409

        if action in ("summarise", "summarize"):
            result = summarise_document(
                document_text=combined_text,
                page_count=total_page_count,
            )
        elif action == "chat":
            if not prompt:
                raise ValueError("Please enter a question.")
            result = analyse_question(
                document_text=combined_text,
                user_prompt=prompt,
            )
        else:
            raise ValueError("Unknown action")

        if is_cancelled(process_id):
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "Process cancelled",
            }), 409

        if g.identity["kind"] == "guest" and incoming:
            mark_guest_limit_used()

        processing_succeeded = True
        return jsonify({
            "success": True,
            "result": result,
            "documents": len(document_contents),
            "pages": total_page_count,
            "session": session_summary(session_id),
        })

    except FileNotFoundError:
        return jsonify({"success": False, "error": "Session not found"}), 404
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception as error:
        app.logger.exception("Document processing failed")
        return jsonify({"success": False, "error": str(error)}), 500
    finally:
        if not processing_succeeded:
            # Remove only objects uploaded during this request.
            for key in uploaded_keys:
                try:
                    s3.delete_object(Bucket=BUCKET_NAME, Key=key)
                except Exception:
                    app.logger.exception("Could not roll back uploaded object %s", key)

            if uploaded_keys:
                with db_connect() as conn:
                    conn.execute(
                        """
                        DELETE FROM public.lucid_documents
                        WHERE storage_key = ANY(%s)
                        """,
                        (uploaded_keys,),
                    )

            if created_session and session_id:
                with db_connect() as conn:
                    conn.execute(
                        """
                        DELETE FROM public.lucid_sessions
                        WHERE id = %s AND owner_type = %s AND owner_id = %s
                        """,
                        (session_id, g.identity["kind"], g.identity["id"]),
                    )
            elif session_id and original_title is not None:
                with db_connect() as conn:
                    conn.execute(
                        "UPDATE public.lucid_sessions SET title = %s WHERE id = %s",
                        (original_title, session_id),
                    )

        if process_id:
            with process_lock:
                active_processes.pop(process_id, None)


# ==================================================
# START SERVER
# ==================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("\n================================")
    print("          LUCID BACKEND")
    print("================================")
    print(f"Model: {GEMINI_MODEL}")
    print(f"Backend: http://127.0.0.1:{port}")
    print("================================\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
