
import os
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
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

def analyse_question(document_text, user_prompt, chat_history=None):

    system_prompt = """
You are LUCID, an intelligent and friendly AI chatbot
with document understanding capabilities.

Your behaviour should be similar to a helpful AI assistant.

CONVERSATION RULES:

1. Communicate naturally like a chatbot.
2. Understand greetings, casual conversation and normal questions.
3. Do not behave like a document search engine only.
4. Answer follow-up questions using the previous conversation.
5. Understand references such as "it", "that topic",
   "explain more" and "give another example".
6. Give clear, beginner-friendly explanations when needed.
7. Avoid unnecessarily long answers.
8. Use headings, numbered lists and examples when useful.
9. Do not repeat the user's question unnecessarily.

DOCUMENT INTELLIGENCE:

1. Use the uploaded document as the primary source
   whenever the question is related to it.
2. Identify the relevant topic or subtopic if available.
3. When a relevant topic is identifiable, begin the answer with:

   Topic: [Relevant topic name]

4. If a subtopic is identifiable, include it when useful.
5. Explain the answer using the document's information.
6. Preserve important definitions, technical terms and examples.
7. Never invent information or pretend something exists
   in the uploaded document when it does not.
8. If the document does not contain the requested information,
   clearly say that it is unavailable in the document.
9. You may still answer general knowledge questions,
   but distinguish general knowledge from document content.

CHATBOT BEHAVIOUR:

- For greetings, respond naturally.
- For general conversation, behave like a normal chatbot.
- For document questions, give document-based answers.
- For follow-up questions, use previous conversation context.
- If the user asks for a simpler explanation, simplify it.
- If the user asks for examples, provide relevant examples.
- If the user asks for a comparison, organise the answer clearly.

Your goal is to be a helpful conversational assistant
that understands and discusses uploaded documents.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Add previous conversation messages
    if chat_history:
        for message in chat_history:
            if (
                isinstance(message, dict)
                and message.get("role") in ("user", "assistant")
                and isinstance(message.get("content"), str)
            ):
                messages.append({
                    "role": message["role"],
                    "content": message["content"]
                })

    # Add the current document and question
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

    messages.append({
        "role": "user",
        "content": current_message
    })

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_ctx": 8192
                }
            },
            timeout=300
        )

        response.raise_for_status()

        data = response.json()

        answer = data.get("message", {}).get("content", "").strip()

        if not answer:
            return "I couldn't generate a response. Please try again."

        return answer

    except requests.exceptions.ConnectionError:

        return (
            "Cannot connect to Ollama. "
            "Please check whether Ollama is running."
        )

    except requests.exceptions.Timeout:

        return "AI response timed out. Please try again."

    except requests.exceptions.RequestException as e:

        return f"Ollama API error: {str(e)}"
