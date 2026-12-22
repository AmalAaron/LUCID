
import os
import sys
import uuid
import json
import re
import hmac
import hashlib
import secrets
import threading
import shutil

from pathlib import Path
from datetime import datetime, timezone
from functools import wraps

import pymupdf as fitz
from docx import Document

from flask import Flask, jsonify, request, g
from flask_cors import CORS


# ==================================================
# CONFIGURATION
# ==================================================

BACKEND_DIR = Path(__file__).resolve().parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from summarise_ai import summarise_document
from document_chat_ai import analyse_question

app = Flask(__name__)

CORS(app, resources={r"/*": {"origins": "*"}})

app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

DATA_FOLDER = BACKEND_DIR / "lucid_data"
USERS_FOLDER = DATA_FOLDER / "users"
GUESTS_FOLDER = DATA_FOLDER / "guests"
USERS_FILE = DATA_FOLDER / "users.json"

for folder in (DATA_FOLDER, USERS_FOLDER, GUESTS_FOLDER):
    folder.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

PBKDF2_ITERATIONS = 310_000

active_tokens = {}
token_lock = threading.Lock()

active_processes = {}
process_lock = threading.Lock()


# ==================================================
# ACCOUNT HELPERS
# ==================================================

def load_users():
    if not USERS_FILE.exists():
        return {}

    try:
        with open(USERS_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, dict) else {}

    except (OSError, json.JSONDecodeError):
        app.logger.exception("Could not read users database")
        raise RuntimeError("The user database could not be read.")


def save_users(users):
    temp_path = USERS_FILE.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(users, file, indent=2)

    os.replace(temp_path, USERS_FILE)


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS
    )

    return salt.hex(), digest.hex()


def verify_password(password, salt_hex, expected_hex):
    salt = bytes.fromhex(salt_hex)

    _, actual = hash_password(password, salt)

    return hmac.compare_digest(actual, expected_hex)


def issue_token(user_id):
    token = secrets.token_urlsafe(40)

    with token_lock:
        active_tokens[token] = user_id

    return token


def get_identity():
    auth_header = request.headers.get("Authorization", "")

    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()

        with token_lock:
            user_id = active_tokens.get(token)

        if user_id:
            return {
                "kind": "user",
                "id": user_id,
                "token": token
            }

    guest_id = request.headers.get("X-Guest-ID", "").strip()

    try:
        uuid.UUID(guest_id)
    except (ValueError, TypeError, AttributeError):
        return None

    return {
        "kind": "guest",
        "id": guest_id,
        "token": None
    }


@app.before_request
def attach_identity():
    g.identity = get_identity()


def require_identity(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):

        if not g.identity:
            return jsonify({
                "success": False,
                "error": "Please sign in or refresh your guest session."
            }), 401

        return fn(*args, **kwargs)

    return wrapper


def owner_folder(identity=None):
    identity = identity or g.identity

    if not identity:
        raise PermissionError("Authentication required")

    base = (
        USERS_FOLDER
        if identity["kind"] == "user"
        else GUESTS_FOLDER
    )

    folder = base / identity["id"]
    folder.mkdir(parents=True, exist_ok=True)

    return folder


# ==================================================
# GUEST QUOTA
# ==================================================

def guest_quota_path(identity=None):
    identity = identity or g.identity

    if identity["kind"] != "guest":
        raise PermissionError("Guest account required")

    return owner_folder(identity) / "guest_limit_used.json"


def is_guest_limit_used(identity=None):
    path = guest_quota_path(identity)

    if not path.exists():
        return False

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        return bool(data.get("used", False))

    except (OSError, json.JSONDecodeError):
        raise RuntimeError("Could not read guest usage information.")


def mark_guest_limit_used(identity=None):
    path = guest_quota_path(identity)

    with open(path, "w", encoding="utf-8") as file:
        json.dump({
            "used": True,
            "used_at": datetime.now(timezone.utc).isoformat()
        }, file, indent=2)


@app.route("/guest/status", methods=["GET"])
@require_identity
def guest_status():

    if g.identity["kind"] != "guest":
        return jsonify({
            "success": False,
            "error": "Guest account required"
        }), 403

    return jsonify({
        "success": True,
        "limit_used": is_guest_limit_used()
    })


# ==================================================
# SESSION HELPERS
# ==================================================

def sessions_folder(identity=None):
    folder = owner_folder(identity) / "sessions"
    folder.mkdir(parents=True, exist_ok=True)

    return folder


def valid_session_id(session_id):
    try:
        uuid.UUID(session_id)
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def session_folder(session_id, identity=None):
    if not valid_session_id(session_id):
        raise ValueError("Invalid session ID")

    return sessions_folder(identity) / session_id


def metadata_path(session_id, identity=None):
    return session_folder(session_id, identity) / "metadata.json"


def read_metadata(session_id, identity=None):
    path = metadata_path(session_id, identity)

    if not path.exists():
        raise FileNotFoundError("Session not found")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_metadata(session_id, metadata, identity=None):
    folder = session_folder(session_id, identity)
    folder.mkdir(parents=True, exist_ok=True)

    path = metadata_path(session_id, identity)
    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    os.replace(temp_path, path)


def create_session(identity=None):
    session_id = str(uuid.uuid4())

    metadata = {
        "id": session_id,
        "title": "New Chat",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "documents": []
    }

    save_metadata(session_id, metadata, identity)

    return metadata


def session_summary(metadata):
    return {
        "id": metadata["id"],
        "title": metadata.get("title", "New Chat"),
        "created_at": metadata.get("created_at", ""),
        "documents": [
            {
                "id": doc["id"],
                "name": doc["name"],
                "pages": doc["pages"]
            }
            for doc in metadata.get("documents", [])
        ]
    }

def list_owner_sessions(identity=None):
    folder = sessions_folder(identity)

    sessions = []

    for child in folder.iterdir():

        if not child.is_dir():
            continue

        path = child / "metadata.json"

        if not path.exists():
            continue

        try:
            with open(path, "r", encoding="utf-8") as file:
                metadata = json.load(file)

            # Only show sessions containing documents.
            if not metadata.get("documents"):
                continue

            sessions.append(session_summary(metadata))

        except Exception:
            app.logger.exception("Could not read session metadata")

    sessions.sort(
        key=lambda item: item["created_at"],
        reverse=True
    )

    return sessions

# ==================================================
# DOCUMENT EXTRACTION
# ==================================================

def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def extract_pdf(file_path):
    extracted_text = []

    with fitz.open(file_path) as pdf:
        page_count = len(pdf)

        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text")

            if page_text.strip():
                extracted_text.append(
                    f"\n\n[PAGE {page_number}]\n{page_text}"
                )

    return "\n".join(extracted_text), page_count


def extract_word(file_path):
    document = Document(file_path)

    extracted_text = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            extracted_text.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip()
                for cell in row.cells
            )

            if row_text.strip():
                extracted_text.append(row_text)

    text = "\n".join(extracted_text)

    word_count = len(text.split())
    estimated_pages = max(1, (word_count + 499) // 500)

    return text, estimated_pages


def extract_document(file_path):
    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_path)

    if extension == ".docx":
        return extract_word(file_path)

    raise ValueError("Unsupported document format")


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

            return jsonify({
                "success": True,
                "message": "Cancellation requested"
            })

    return jsonify({
        "success": False,
        "message": "Process not found or already completed"
    }), 404


# ==================================================
# AUTHENTICATION ROUTES
# ==================================================

@app.route("/auth/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}

    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    if len(email) > 254 or not re.fullmatch(
        r"[^@\s]+@[^@\s]+\.[^@\s]+", email
    ):
        return jsonify({
            "success": False,
            "error": "Enter a valid email address."
        }), 400

    if len(password) < 8:
        return jsonify({
            "success": False,
            "error": "Password must contain at least 8 characters."
        }), 400

    if len(password) > 128:
        return jsonify({
            "success": False,
            "error": "Password is too long."
        }), 400

    users = load_users()

    if email in users:
        return jsonify({
            "success": False,
            "error": "An account with this email already exists. Please log in."
        }), 409

    user_id = str(uuid.uuid4())

    salt, password_hash = hash_password(password)

    users[email] = {
        "id": user_id,
        "email": email,
        "salt": salt,
        "password_hash": password_hash,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    save_users(users)

    (USERS_FOLDER / user_id / "sessions").mkdir(
        parents=True,
        exist_ok=True
    )

    token = issue_token(user_id)

    return jsonify({
        "success": True,
        "token": token,
        "user": {
            "id": user_id,
            "email": email
        }
    }), 201


@app.route("/auth/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}

    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    user = load_users().get(email)

    if not user or not verify_password(
        password,
        user["salt"],
        user["password_hash"]
    ):
        return jsonify({
            "success": False,
            "error": "Incorrect email or password."
        }), 401

    token = issue_token(user["id"])

    return jsonify({
        "success": True,
        "token": token,
        "user": {
            "id": user["id"],
            "email": user["email"]
        }
    })


@app.route("/auth/me", methods=["GET"])
@require_identity
def auth_me():

    if g.identity["kind"] == "guest":
        return jsonify({
            "success": True,
            "authenticated": False
        })

    users = load_users()

    user = next(
        (u for u in users.values() if u["id"] == g.identity["id"]),
        None
    )

    if not user:
        return jsonify({
            "success": False,
            "error": "Account not found."
        }), 401

    return jsonify({
        "success": True,
        "authenticated": True,
        "user": {
            "id": user["id"],
            "email": user["email"]
        }
    })


@app.route("/auth/logout", methods=["POST"])
@require_identity
def logout():

    token = g.identity.get("token")

    if token:
        with token_lock:
            active_tokens.pop(token, None)

    return jsonify({"success": True})


@app.route("/guest/cleanup", methods=["POST"])
@require_identity
def cleanup_guest():

    if g.identity["kind"] != "guest":
        return jsonify({
            "success": False,
            "error": "This endpoint is for guest sessions only."
        }), 403

    guest_folder = GUESTS_FOLDER / g.identity["id"]

    if guest_folder.exists():
        shutil.rmtree(guest_folder)

    return jsonify({
        "success": True,
        "message": "Temporary guest data deleted."
    })


# ==================================================
# HEALTH
# ==================================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "success": True,
        "status": "LUCID backend is running",
        "model": OLLAMA_MODEL
    })


# ==================================================
# SESSION ROUTES
# ==================================================

@app.route("/sessions", methods=["GET"])
@require_identity
def list_sessions():
    return jsonify({
        "success": True,
        "sessions": list_owner_sessions()
    })


@app.route("/sessions", methods=["POST"])
@require_identity
def new_session():
    metadata = create_session()

    return jsonify({
        "success": True,
        "session": session_summary(metadata)
    })


@app.route("/sessions/<session_id>", methods=["GET"])
@require_identity
def get_session(session_id):

    try:
        metadata = read_metadata(session_id)

        return jsonify({
            "success": True,
            "session": session_summary(metadata)
        })

    except (FileNotFoundError, ValueError) as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 404


@app.route("/sessions/<session_id>", methods=["PATCH"])
@require_identity
def rename_session(session_id):

    try:
        metadata = read_metadata(session_id)

        data = request.get_json(silent=True) or {}
        title = str(data.get("title", "")).strip()

        if not title:
            return jsonify({
                "success": False,
                "error": "Chat name cannot be empty"
            }), 400

        if len(title) > 80:
            return jsonify({
                "success": False,
                "error": "Chat name must be 80 characters or fewer"
            }), 400

        metadata["title"] = title

        save_metadata(session_id, metadata)

        return jsonify({
            "success": True,
            "session": session_summary(metadata)
        })

    except (FileNotFoundError, ValueError) as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 404


@app.route("/sessions/<session_id>", methods=["DELETE"])
@require_identity
def delete_session(session_id):

    try:
        folder = session_folder(session_id)

        if not folder.exists():
            return jsonify({
                "success": False,
                "error": "Session not found"
            }), 404

        shutil.rmtree(folder)

        return jsonify({
            "success": True,
            "message": "Chat and its documents deleted"
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


@app.route(
    "/sessions/<session_id>/documents/<document_id>",
    methods=["DELETE"]
)
@require_identity
def delete_document(session_id, document_id):

    try:
        metadata = read_metadata(session_id)

        document = next(
            (
                item for item in metadata.get("documents", [])
                if item["id"] == document_id
            ),
            None
        )

        if not document:
            return jsonify({
                "success": False,
                "error": "Document not found"
            }), 404

        file_path = (
            session_folder(session_id) / document["stored_name"]
        )

        file_path.unlink(missing_ok=True)

        metadata["documents"] = [
            item
            for item in metadata["documents"]
            if item["id"] != document_id
        ]

        if not metadata["documents"]:
            metadata["title"] = "New Chat"

        save_metadata(session_id, metadata)

        return jsonify({
            "success": True,
            "message": "Document deleted",
            "session": session_summary(metadata)
        })

    except (FileNotFoundError, ValueError) as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 404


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

    newly_saved_paths = []
    original_metadata = None
    metadata = None
    folder = None
    processing_succeeded = False
    created_session = False

    try:
        # ------------------------------------------
        # GET INCOMING FILES
        # ------------------------------------------

        files = request.files.getlist("files")

        incoming = [
            file for file in files
            if file and file.filename
        ]

        action = request.form.get("action", "chat").lower()
        prompt = request.form.get("prompt", "").strip()

        # ------------------------------------------
        # SESSION HANDLING
        # ------------------------------------------

        if session_id:

            if not valid_session_id(session_id):
                raise ValueError("Invalid session ID")

            metadata = read_metadata(session_id)

        else:

            # A temporary blank chat cannot be saved.
            # A session is created only when a document arrives.
            if not incoming:
                raise ValueError("Upload a document first.")

            metadata = create_session(g.identity)
            session_id = metadata["id"]
            created_session = True

        original_metadata = json.loads(json.dumps(metadata))

        folder = session_folder(session_id)

        # ------------------------------------------
        # GUEST RESTRICTIONS
        # ------------------------------------------

        if g.identity["kind"] == "guest":

            if any(
                Path(file.filename).suffix.lower() != ".pdf"
                for file in incoming
            ):
                return jsonify({
                    "success": False,
                    "error": (
                        "Guest access supports PDF files only. "
                        "Please sign in for Word documents."
                    )
                }), 403

            if len(incoming) > 1:
                return jsonify({
                    "success": False,
                    "error": "Guest access allows one PDF at a time."
                }), 403

            if is_guest_limit_used() and incoming:
                return jsonify({
                    "success": False,
                    "error": (
                        "Your guest processing limit has been reached. "
                        "Please sign in to upload another document."
                    )
                }), 403

        # ------------------------------------------
        # VALIDATE AND SAVE FILES
        # ------------------------------------------

        for file in incoming:

            if not allowed_file(file.filename):
                raise ValueError(
                    f"Unsupported file: {file.filename}"
                )

            original_name = Path(file.filename).name

            document_id = str(uuid.uuid4())

            extension = Path(original_name).suffix.lower()

            stored_name = f"{document_id}{extension}"

            file_path = folder / stored_name

            folder.mkdir(parents=True, exist_ok=True)

            file.save(file_path)

            newly_saved_paths.append(file_path)

            extracted_text, page_count = extract_document(file_path)

            if not extracted_text.strip():
                raise ValueError(
                    f"No readable text found in {original_name}"
                )

            metadata.setdefault("documents", []).append({
                "id": document_id,
                "name": original_name,
                "stored_name": stored_name,
                "pages": page_count
            })

            print(
                f"Saved document: {original_name} ({page_count} pages)"
            )

        if not metadata.get("documents"):
            raise ValueError("Upload a document first.")

        if is_cancelled(process_id):
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "Process cancelled"
            }), 409

        # ------------------------------------------
        # EXTRACT ALL DOCUMENTS IN CURRENT CHAT
        # ------------------------------------------

        document_contents = []
        total_page_count = 0

        for doc in metadata["documents"]:

            file_path = folder / doc["stored_name"]

            if not file_path.exists():
                continue

            extracted_text, page_count = extract_document(file_path)

            if extracted_text.strip():
                document_contents.append(
                    f"\nDOCUMENT: {doc['name']}\n{extracted_text}"
                )

                total_page_count += page_count

        if not document_contents:
            raise ValueError(
                "No readable documents found in this session."
            )

        combined_text = "\n\n".join(document_contents)

        print("\n========== LUCID DOCUMENT PROCESSING ==========")
        print(f"Owner: {g.identity['kind']}:{g.identity['id']}")
        print(f"Session: {session_id}")
        print(f"Documents: {len(document_contents)}")
        print(f"Pages: {total_page_count}")
        print(f"Action: {action}")
        print("==============================================\n")

        # ------------------------------------------
        # UPDATE SESSION TITLE
        # ------------------------------------------

        if metadata.get("title") == "New Chat":
            metadata["title"] = metadata["documents"][0]["name"]

        save_metadata(session_id, metadata)

        # ------------------------------------------
        # AI PROCESSING
        # ------------------------------------------

        if is_cancelled(process_id):
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "Process cancelled"
            }), 409

        if action in ("summarise", "summarize"):

            result = summarise_document(
                document_text=combined_text,
                page_count=total_page_count
            )

        elif action == "chat":

            if not prompt:
                raise ValueError("Please enter a question.")

            result = analyse_question(
                document_text=combined_text,
                user_prompt=prompt
            )

        else:
            raise ValueError("Unknown action")

        if is_cancelled(process_id):
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "Process cancelled"
            }), 409

        # ------------------------------------------
        # MARK GUEST QUOTA AS USED
        # ------------------------------------------

        if g.identity["kind"] == "guest" and incoming:
            mark_guest_limit_used()

        processing_succeeded = True

        return jsonify({
            "success": True,
            "result": result,
            "documents": len(document_contents),
            "pages": total_page_count,
            "session": session_summary(metadata)
        })

    except FileNotFoundError:
        return jsonify({
            "success": False,
            "error": "Session not found"
        }), 404

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception as error:
        app.logger.exception("Document processing failed")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500

    finally:

        # ------------------------------------------
        # ROLLBACK FAILED PROCESSING
        # ------------------------------------------

        if not processing_succeeded:

            # Remove newly uploaded files.
            for file_path in newly_saved_paths:
                file_path.unlink(missing_ok=True)

            if created_session and session_id:
                # This session was created for this failed upload.
                # Remove it completely so it cannot appear in History.
                try:
                    failed_folder = session_folder(session_id)

                    if failed_folder.exists():
                        shutil.rmtree(failed_folder)

                except Exception:
                    app.logger.exception(
                        "Could not remove failed temporary session"
                    )

            elif original_metadata is not None and session_id:
                # Existing session: restore its original metadata.
                try:
                    save_metadata(
                        session_id,
                        original_metadata
                    )

                except Exception:
                    app.logger.exception(
                        "Could not restore session metadata"
                    )

        if process_id:
            with process_lock:
                active_processes.pop(process_id, None)


# ==================================================
# START SERVER
# ==================================================

if __name__ == "__main__":

    print("\n================================")
    print("          LUCID BACKEND")
    print("================================")
    print(f"Model: {OLLAMA_MODEL}")
    print("Backend: http://127.0.0.1:5000")
    print("Health: http://127.0.0.1:5000/health")
    print("================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True
    )
