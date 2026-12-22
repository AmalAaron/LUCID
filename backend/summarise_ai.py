
import os
import re
import time
import requests
from pathlib import Path
from dotenv import load_dotenv


# ==================================================
# ENVIRONMENT CONFIGURATION
# ==================================================

ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_FILE)

GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("GOOGLE_API_KEY")
)

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

GEMINI_TIMEOUT = 180
GEMINI_RETRIES = 2
GEMINI_CHUNK_OUTPUT = 1800
GEMINI_FINAL_OUTPUT = 6000

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

OLLAMA_CONTEXT_SIZE = 8192
OLLAMA_CHUNK_CHARACTERS = 12000
OLLAMA_CHUNK_OUTPUT = 1800
OLLAMA_FINAL_OUTPUT = 4000


# ==================================================
# COMMON SYSTEM INSTRUCTIONS
# ==================================================

SUMMARY_SYSTEM_PROMPT = """
You are LUCID, a professional academic document
summarisation and study-notes assistant.

Your responsibility is to transform uploaded academic
documents into clear, comprehensive and easy-to-read
study material.

The final result must feel like professionally written
textbook notes, not automatically generated bullet-point
notes.

CONTENT ACCURACY

1. Use only information contained in the supplied document.
2. Never invent facts, explanations, examples or references.
3. Preserve the original meaning of every concept.
4. Retain important technical information and terminology.
5. Do not omit important information to make the output shorter.
6. Preserve definitions, explanations, formulas and equations.
7. Preserve examples and their relevant explanations.
8. Include classifications, characteristics, advantages,
   disadvantages and applications wherever provided.
9. Preserve important comparisons and distinctions.
10. Maintain the original technical depth of the material.

WRITING STYLE

11. Write in clear, natural and professional English.
12. Explain concepts in complete, meaningful sentences.
13. Write explanations as readable paragraphs.
14. Avoid unnecessarily long paragraphs.
15. Avoid excessive bullet points.
16. Do not convert every sentence into a separate bullet.
17. Use lists only when presenting multiple related items,
    classifications, characteristics or actual steps.
18. Use numbered lists only for sequential procedures.
19. Explain technical terminology clearly.
20. Avoid unnecessary repetition.
21. Do not use casual expressions or conversational language.
22. Do not include personal opinions.
23. Ensure correct grammar and spelling.

HEADING AND STRUCTURE RULES

24. Start directly with the first relevant topic.
25. Give every major topic its own heading.
26. Place related subtopics under the appropriate main topic.
27. Write headings as ordinary plain text.
28. Do not use Markdown heading syntax.
29. Do not use hash symbols for headings.
30. Keep headings short, meaningful and descriptive.
31. Place a blank line after every heading.
32. Separate different topics with appropriate spacing.
33. Do not create unnecessary headings for individual sentences.

FORMATTING RESTRICTIONS

34. Do not use Markdown bold or italic markers.
35. Do not use asterisks for decoration or bullet points.
36. Do not use hash symbols.
37. Do not use decorative lines or unnecessary symbols.
38. Do not use emojis.
39. Do not use Markdown tables.
40. Do not surround formulas with unnecessary formatting symbols.
41. Preserve the actual mathematical notation and equations.
42. Avoid excessive numbering.

READABILITY

43. The notes must be comfortable to read continuously.
44. Use natural transitions between related explanations.
45. Give sufficient explanation instead of merely listing keywords.
46. Keep related information together.
47. Make complex topics easier to understand without
    oversimplifying their meaning.
48. Use examples to clarify concepts whenever the document
    provides them.
49. Avoid repeating the same definition in multiple sections.
50. Make the final result suitable for college learning
    and examination preparation.

FINAL OUTPUT REQUIREMENTS

The result must resemble well-written academic study material.

Use clear headings, properly separated paragraphs,
meaningful explanations and occasional lists where necessary.

Do not include an introduction about the summarisation process.

Do not write phrases such as:
"Here is your summary."
"Based on the uploaded document."
"I hope this helps."

Start directly with the document's first relevant topic.

These formatting requirements must be followed throughout
the entire response.
"""


# ==================================================
# TEXT CHUNKING
# ==================================================

def split_document_into_chunks(
    document_text,
    max_characters=OLLAMA_CHUNK_CHARACTERS
):

    paragraphs = document_text.splitlines()

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if len(paragraph) > max_characters:

            if current_chunk.strip():
                chunks.append(current_chunk.strip())
                current_chunk = ""

            for index in range(
                0,
                len(paragraph),
                max_characters
            ):

                chunks.append(
                    paragraph[index:index + max_characters]
                )

            continue

        if len(current_chunk) + len(paragraph) + 2 <= max_characters:

            if current_chunk:
                current_chunk += "\n\n"

            current_chunk += paragraph

        else:

            if current_chunk.strip():
                chunks.append(current_chunk.strip())

            current_chunk = paragraph

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# ==================================================
# OUTPUT CLEANING
# ==================================================

def clean_summary_output(text):

    if not text:
        return ""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove Markdown heading symbols.
    text = re.sub(
        r"(?m)^\s*#{1,6}\s*",
        "",
        text
    )

    # Remove bold markers.
    text = text.replace("**", "")

    # Remove italic markers without removing multiplication
    # symbols or other mathematical content.
    text = re.sub(
        r"(?<!\w)\*([^*\n]+)\*(?!\w)",
        r"\1",
        text
    )

    # Remove Markdown code formatting.
    text = text.replace("```", "")
    text = text.replace("`", "")

    # Remove Markdown horizontal separators.
    text = re.sub(
        r"(?m)^\s*[-_]{3,}\s*$",
        "",
        text
    )

    # Remove decorative bullet prefixes.
    # Actual numbered steps are preserved.
    text = re.sub(
        r"(?m)^\s*[-*+]\s+",
        "",
        text
    )

    # Remove Markdown blockquote prefixes.
    text = re.sub(
        r"(?m)^\s*>\s?",
        "",
        text
    )

    # Remove unnecessary dollar signs around equations.
    text = text.replace("$$", "")
    text = text.replace("$", "")

    # Remove excessive blank lines.
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    # Clean individual lines.
    lines = []
    previous_blank = False

    for line in text.split("\n"):

        line = line.strip()

        if not line:

            if lines and not previous_blank:
                lines.append("")

            previous_blank = True
            continue

        lines.append(line)
        previous_blank = False

    return "\n".join(lines).strip()


# ==================================================
# OLLAMA API
# ==================================================

def ask_ollama(
    prompt,
    max_output=OLLAMA_CHUNK_OUTPUT
):

    payload = {

        "model": OLLAMA_MODEL,

        "messages": [

            {
                "role": "system",
                "content": SUMMARY_SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": prompt
            }

        ],

        "stream": False,

        "options": {

            "num_ctx": OLLAMA_CONTEXT_SIZE,

            "num_predict": max_output,

            "temperature": 0.2

        }

    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600
    )

    response.raise_for_status()

    result = response.json()

    answer = (
        result.get("message", {})
        .get("content", "")
        .strip()
    )

    if not answer:

        raise RuntimeError(
            "Ollama returned an empty summary."
        )

    return clean_summary_output(answer)


# ==================================================
# GEMINI API
# ==================================================

def ask_gemini(
    prompt,
    max_output=GEMINI_CHUNK_OUTPUT
):

    if not GEMINI_API_KEY:

        raise RuntimeError(
            "Gemini API key not found. "
            f"Add GEMINI_API_KEY to {ENV_FILE}"
        )

    payload = {

        "systemInstruction": {

            "parts": [

                {
                    "text": SUMMARY_SYSTEM_PROMPT
                }

            ]

        },

        "contents": [

            {

                "role": "user",

                "parts": [

                    {
                        "text": prompt
                    }

                ]

            }

        ],

        "generationConfig": {

            "temperature": 0.2,

            "maxOutputTokens": max_output

        }

    }

    retryable_statuses = {
        429,
        500,
        502,
        503,
        504
    }

    for attempt in range(GEMINI_RETRIES + 1):

        try:

            response = requests.post(

                GEMINI_URL,

                headers={

                    "Content-Type": "application/json",

                    "x-goog-api-key": GEMINI_API_KEY

                },

                json=payload,

                timeout=GEMINI_TIMEOUT

            )

            if (
                response.status_code in retryable_statuses
                and attempt < GEMINI_RETRIES
            ):

                wait_seconds = 2 ** attempt

                print(
                    f"Gemini temporary error "
                    f"{response.status_code}. "
                    f"Retrying in {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)
                continue

            if not response.ok:

                try:

                    error_data = response.json()

                    error_message = (
                        error_data.get("error", {})
                        .get("message", response.text)
                    )

                except ValueError:

                    error_message = response.text

                raise RuntimeError(
                    f"Gemini API error "
                    f"{response.status_code}: {error_message}"
                )

            result = response.json()

            candidates = result.get(
                "candidates",
                []
            )

            if not candidates:

                raise RuntimeError(
                    "Gemini returned no response candidates."
                )

            candidate = candidates[0]

            parts = (
                candidate.get("content", {})
                .get("parts", [])
            )

            answer = "\n".join(

                part.get("text", "")

                for part in parts

                if part.get("text")

            ).strip()

            if not answer:

                finish_reason = candidate.get(
                    "finishReason",
                    "Unknown"
                )

                raise RuntimeError(
                    "Gemini returned an empty response. "
                    f"Finish reason: {finish_reason}"
                )

            return clean_summary_output(answer)

        except requests.exceptions.Timeout as error:

            if attempt < GEMINI_RETRIES:

                wait_seconds = 2 ** attempt

                print(
                    f"Gemini timed out. "
                    f"Retrying in {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)
                continue

            raise RuntimeError(
                "Gemini request timed out."
            ) from error

    raise RuntimeError(
        "Gemini failed after multiple attempts."
    )


# ==================================================
# CHUNK SUMMARISATION
# ==================================================

def summarise_chunk(
    chunk,
    ask_function,
    chunk_number,
    total_chunks,
    provider_name
):

    print(
        f"{provider_name}: "
        f"Processing section {chunk_number}/{total_chunks}"
    )

    prompt = f"""
Create a detailed and readable set of academic notes
from the following section of the uploaded document.

IMPORTANT PRESENTATION REQUIREMENTS:

Write naturally, as though preparing a textbook
for a college student.

Begin with the main topic of this section.

Organise the content into meaningful topics
and related subtopics.

Explain concepts in complete paragraphs.

Do not turn every sentence into a separate list item.

Use lists only when presenting actual classifications,
multiple related characteristics or sequential steps.

Keep definitions together with their explanations.

Explain the meaning and importance of technical terms.

Preserve every important formula, equation,
example, comparison and technical explanation.

Use clear spacing between different topics.

Do not repeat information unnecessarily.

Do not use Markdown heading symbols, asterisks,
decorative characters or unnecessary formatting.

Do not introduce information that is absent
from the original document.

Do not write a conversational introduction.

DOCUMENT SECTION:

{chunk}

Create the study notes now.
"""

    summary = ask_function(prompt)

    if not summary.strip():

        raise RuntimeError(
            f"{provider_name} returned an empty chunk summary."
        )

    return summary


# ==================================================
# FINAL SUMMARY COMBINATION
# ==================================================

def create_final_summary(
    summaries,
    ask_function,
    provider_name
):

    combined_summaries = "\n\n".join(summaries)

    final_prompt = f"""
You are preparing the final version of LUCID's
academic study notes.

The supplied content consists of summaries from
different sections of the same uploaded document.

Your task is to combine them into one complete,
well-organised and easy-to-read study document.

ORGANISATION

Arrange the topics in a logical order.

Combine related sections.

Remove repeated explanations.

Keep each topic and its related subtopics together.

Do not lose important information while combining sections.

READABILITY

Write explanations as natural, meaningful paragraphs.

Use clear topic headings and appropriate spacing.

Avoid making every sentence a separate list item.

Use lists only when they genuinely improve readability.

Avoid unnecessarily short, fragmented explanations.

Keep related concepts together.

CONTENT PRESERVATION

Preserve all important definitions.

Preserve formulas and mathematical expressions.

Preserve examples and calculations.

Preserve technical explanations.

Preserve classifications and comparisons.

Preserve important advantages, disadvantages
and applications wherever present.

ACCURACY

Use only the supplied section summaries.

Do not invent information.

Do not introduce outside knowledge.

Do not change the meaning of the original material.

FORMATTING

Write headings as plain text.

Do not use #, ## or ###.

Do not use Markdown bold or italic markers.

Do not use asterisks, decorative symbols
or unnecessary formatting.

Separate topics using blank lines.

FINAL OUTPUT

Produce comprehensive, professionally written
college study notes.

The notes must feel like a well-written textbook
that is comfortable to read from beginning to end.

Start directly with the first topic.

Do not mention that this is a combined summary.

SECTION SUMMARIES:

{combined_summaries}

Now produce the final study notes.
"""

    if provider_name == "Gemini":

        output_limit = GEMINI_FINAL_OUTPUT

    else:

        output_limit = OLLAMA_FINAL_OUTPUT

    print(
        f"{provider_name}: Creating final study notes..."
    )

    final_summary = ask_function(
        final_prompt,
        max_output=output_limit
    )

    if not final_summary.strip():

        raise RuntimeError(
            f"{provider_name} returned an empty final summary."
        )

    return clean_summary_output(final_summary)


# ==================================================
# SHARED SUMMARISATION PIPELINE
# ==================================================

def summarise_document_with_model(
    document_text,
    ask_function,
    provider_name
):

    chunks = split_document_into_chunks(
        document_text
    )

    if not chunks:

        raise RuntimeError(
            "No readable document content was found."
        )

    print(
        f"\n{provider_name} processing "
        f"{len(chunks)} document sections."
    )

    summaries = []

    for index, chunk in enumerate(chunks):

        summary = summarise_chunk(

            chunk=chunk,

            ask_function=ask_function,

            chunk_number=index + 1,

            total_chunks=len(chunks),

            provider_name=provider_name

        )

        summaries.append(summary)

    print(
        f"{provider_name}: "
        "Combining section summaries..."
    )

    final_summary = create_final_summary(

        summaries=summaries,

        ask_function=ask_function,

        provider_name=provider_name

    )

    return final_summary


# ==================================================
# GEMINI SUMMARISATION
# ==================================================

def summarise_with_gemini(document_text):

    return summarise_document_with_model(

        document_text=document_text,

        ask_function=ask_gemini,

        provider_name="Gemini"

    )


# ==================================================
# OLLAMA SUMMARISATION
# ==================================================

def summarise_with_ollama(document_text):

    return summarise_document_with_model(

        document_text=document_text,

        ask_function=ask_ollama,

        provider_name="Ollama"

    )


# ==================================================
# MAIN FUNCTION CALLED BY main.py
# ==================================================

def summarise_document(
    document_text,
    page_count
):

    if not document_text or not document_text.strip():

        return (
            "No readable text was found "
            "in the uploaded document."
        )

    if (
        not isinstance(page_count, int)
        or page_count < 1
    ):

        raise ValueError(
            "A valid document page count is required."
        )

    print("\n========== LUCID SUMMARISATION ==========")

    print(f"Total pages: {page_count}")

    print(f"Total characters: {len(document_text)}")

    print(f"Gemini model: {GEMINI_MODEL}")

    print(f"Ollama model: {OLLAMA_MODEL}")

    print(
        f"Gemini API key detected: "
        f"{'Yes' if GEMINI_API_KEY else 'No'}"
    )

    print("=========================================")

    # --------------------------------------------------
    # TRY GEMINI FIRST
    # --------------------------------------------------

    if GEMINI_API_KEY:

        try:

            print("\nStarting Gemini summarisation...")

            result = summarise_with_gemini(
                document_text
            )

            print(
                "\nGemini summarisation completed successfully."
            )

            return result

        except Exception as gemini_error:

            print(
                f"\nGemini failed: {gemini_error}"
            )

            print(
                "Switching to Ollama..."
            )

    else:

        print(
            "\nGemini API key not found. "
            "Using Ollama directly."
        )

    # --------------------------------------------------
    # OLLAMA FALLBACK
    # --------------------------------------------------

    try:

        print("\nStarting Ollama summarisation...")

        result = summarise_with_ollama(
            document_text
        )

        print(
            "\nOllama summarisation completed successfully."
        )

        return result

    except Exception as ollama_error:

        print(
            f"\nOllama failed: {ollama_error}"
        )

        return (
            "Document summarisation failed.\n\n"
            f"Ollama error: {ollama_error}"
        )
