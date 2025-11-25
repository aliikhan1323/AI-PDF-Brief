import os
import re
from typing import Iterable, List
from dotenv import load_dotenv

import gradio as gr
from pypdf import PdfReader
from openai import OpenAI

# Load environment variables
# Get the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")

# Load .env file from the same directory as app.py
load_dotenv(ENV_PATH)

# Initialize API client
openai_client = None

# Get API key from environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Debug: Check if .env file exists and if key is loaded
if not os.path.exists(ENV_PATH):
    print(f"Warning: .env file not found at {ENV_PATH}")
    print("Please create a .env file in the project root with: OPENAI_API_KEY=your_key_here")
else:
    print(f"[OK] Found .env file at {ENV_PATH}")

if OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    print("[OK] OpenAI API key loaded successfully")
else:
    print("[ERROR] OpenAI API key not found. Please check your .env file.")

PROMPT_TEMPLATE = """You are an expert research assistant. Read the PDF chunk below
and summarize it in 3 to 6 short sentences, each on its own line. Emphasize the
topic, key findings, and important implications. Avoid filler text.

<document>
{content}
</document>

Summary:
"""

FINAL_PROMPT_TEMPLATE = """You previously wrote partial notes about a PDF. Combine the
notes into a polished summary of 3 to 6 short sentences (each on a new line).
Highlight objectives, methods (if applicable), main insights, and takeaways.
Stay within six sentences and avoid bullet symbols.

Partial notes:
{content}

Final summary:
"""


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF file."""
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)
    return "\n".join(pages)


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, max_chars: int = 8000, overlap: int = 500) -> List[str]:
    """Split text into chunks for processing."""
    if len(text) <= max_chars:
        return [text]
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        if end >= len(text):
            chunks.append(text[start:])
            break
        
        # Try to break at sentence boundary
        last_period = text.rfind(".", start, end)
        if last_period > start:
            end = last_period + 1
        
        chunks.append(text[start:end])
        start = end - overlap
    
    return chunks


def post_process_summary(summary: str) -> str:
    """Post-process summary to ensure 3-6 sentences."""
    lines = [line.strip(" -•") for line in summary.strip().splitlines() if line.strip()]
    if not lines:
        sentences = re.split(r"(?<=[.!?])\s+", summary.strip())
        lines = [s.strip() for s in sentences if s.strip()]

    if len(lines) > 6:
        lines = lines[:6]
    elif len(lines) < 3:
        extra_sentences = re.split(r"(?<=[.!?])\s+", summary.strip())
        for sent in extra_sentences:
            normalized = sent.strip()
            if normalized and normalized not in lines:
                lines.append(normalized)
            if len(lines) == 3:
                break

    return "\n".join(lines)


def generate_summary_openai(content: str, is_final: bool = False) -> str:
    """Generate summary using OpenAI API."""
    if not openai_client:
        return "Error: OpenAI API key not found. Please set OPENAI_API_KEY in .env file."
    
    prompt_template = FINAL_PROMPT_TEMPLATE if is_final else PROMPT_TEMPLATE
    prompt = prompt_template.format(content=content)
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert research assistant that creates concise summaries."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=300,
        )
        completion = response.choices[0].message.content.strip()
        return post_process_summary(completion)
    except Exception as e:
        return f"Error calling OpenAI API: {str(e)}"


def generate_summary(content: str, is_final: bool = False) -> str:
    """Generate summary using OpenAI API."""
    return generate_summary_openai(content, is_final)


def summarize_pdf(pdf_file) -> str:
    """Main function to summarize PDF."""
    if pdf_file is None:
        return "Please upload a PDF to summarize."
    
    # Check API key availability
    if not OPENAI_API_KEY:
        return "Error: OpenAI API key not found. Please set OPENAI_API_KEY in .env file."

    try:
        raw_text = extract_text_from_pdf(pdf_file.name)
    except Exception as exc:
        return f"Failed to read PDF: {exc}"

    cleaned = normalize_whitespace(raw_text)
    if not cleaned:
        return "No extractable text found in the PDF."

    # For longer documents, we'll process the entire text at once
    # OpenAI API can handle reasonably large inputs
    if len(cleaned) > 100000:  # If very long, chunk it
        chunks = chunk_text(cleaned)
        if not chunks:
            return "Unable to create text chunks from the PDF."
        
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            summary = generate_summary(chunk)
            chunk_summaries.append(summary)
        
        combined_notes = " ".join(chunk_summaries)
        final_summary = generate_summary(combined_notes, is_final=True)
    else:
        # For shorter documents, summarize directly
        final_summary = generate_summary(cleaned, is_final=False)
        # Post-process to ensure 3-6 sentences
        final_summary = post_process_summary(final_summary)
    
    return final_summary


def build_interface():
    """Build Gradio interface."""
    with gr.Blocks(title="PDF Summarizer with OpenAI API") as demo:
        gr.Markdown(
            """
            # PDF Summarizer
            Upload a PDF and the system will process it using OpenAI API.
            The system will read the entire document and return a concise 3–6 sentence summary.
            
            **Note:** Make sure to set your OpenAI API key in the `.env` file:
            - `OPENAI_API_KEY=your_key_here`
            """
        )

        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])

        summarize_button = gr.Button("Generate Summary", variant="primary")
        summary_output = gr.Textbox(
            label="Summary (3–6 sentences)", lines=8, interactive=False
        )

        summarize_button.click(
            fn=summarize_pdf, inputs=[pdf_input], outputs=summary_output
        )

    return demo


if __name__ == "__main__":
    demo = build_interface()
    port = int(os.getenv("PORT", 7862))  # Use 7862 as default to avoid conflicts
    demo.launch(server_name="127.0.0.1", server_port=port, share=False)
