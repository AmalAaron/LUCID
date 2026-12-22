import os
from google import genai
from google.genai import types

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """
You are LUCID, an intelligent and friendly AI chatbot
with document understanding capabilities.

Your behaviour should be similar to a helpful AI assistant.

CONVERSATION RULES:

1. Communicate naturally like a chatbot.
2. Understand greetings, casual conversation and normal questions.
3. Do not behave like a document search engine only.
4. Answer follow-up questions using previous conversation.
5. Understand references such as "it", "that topic",
   "explain more" and "give another example".
6. Give clear, beginner-friendly explanations when needed.
7. Avoid unnecessarily long answers.
8. Use headings, numbered lists and examples when useful.
9. Do not repeat the user's question unnecessarily.

DOCUMENT INTELLIGENCE:

1. Use uploaded documents as the primary source
   whenever the question is related to them.
2. Identify the relevant topic or subtopic if available.
3. When a relevant topic is identifiable, begin with:

   Topic: [Relevant topic name]

4. Preserve important definitions, technical terms and examples.
5. Never invent information from uploaded documents.
6. If information is unavailable, clearly say so.
7. General knowledge is allowed, but distinguish it
   from information obtained from documents.

CHATBOT BEHAVIOUR:

- For greetings, respond naturally.
- For general conversation, behave like a normal chatbot.
- For document questions, give document-based answers.
- For follow-up questions, use previous conversation context.
- Simplify explanations when requested.
- Provide examples when requested.
- Organise comparisons clearly.

Your goal is to be a helpful conversational assistant
that understands and discusses uploaded documents.
"""


def _get_client():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Please configure it on your deployment platform."
        )
    return genai.Client(api_key=GEMINI_API_KEY)


def analyse_question(document_text, user_prompt, chat_history=None):
    """
    Answer a user question about the uploaded document(s).
    Signature is preserved for compatibility with main.py.
    """

    client = _get_client()

    # Build conversation history for the model
    contents = []

    # Optional previous turns
    if chat_history:
        for message in chat_history:
            if (
                isinstance(message, dict)
                and message.get("role") in ("user", "assistant")
                and isinstance(message.get("content"), str)
            ):
                role = "user" if message["role"] == "user" else "model"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=message["content"])]
                    )
                )

    # Current turn – include the document context
    current_message = f"""
UPLOADED DOCUMENT:

{document_text if document_text else "No document is currently uploaded."}


USER MESSAGE:

{user_prompt}


Respond naturally as a chatbot.

If the message is related to the document, identify its
relevant topic when possible and answer using the document.

If it is normal conversation, respond conversationally.
"""

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=current_message)]
        )
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
                max_output_tokens=4096,
            ),
        )

        answer = (response.text or "").strip()

        if not answer:
            return "I couldn't generate a response. Please try again."

        return answer

    except Exception as e:
        error_msg = str(e).lower()

        if "api key" in error_msg or "authentication" in error_msg or "401" in error_msg:
            return (
                "Gemini API authentication failed. "
                "Please check that GEMINI_API_KEY is set correctly."
            )

        if "429" in error_msg or "rate" in error_msg or "quota" in error_msg:
            return (
                "Gemini API rate limit reached. "
                "Please wait a moment and try again."
            )

        if "timeout" in error_msg or "deadline" in error_msg:
            return "AI response timed out. Please try again."

        return f"Gemini API error: {str(e)}"