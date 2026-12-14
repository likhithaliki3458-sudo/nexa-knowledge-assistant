
import streamlit as st
import io
import re
import pytesseract
import pypdfium2 as pdfium
import os

if os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from knowledge_base import KnowledgeEngine

st.set_page_config(
    page_title="Nexa | Knowledge Assistant",
    page_icon="📘",
    layout="wide"
)

# ---------------------- DESIGN ----------------------

st.markdown("""
<style>
.stApp {
    background: #F5F7FB;
    color: #17243A;
}
header[data-testid="stHeader"] {
    background: rgba(245,247,251,0.9);
}
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E3E8F0;
}
h1, h2, h3, p, label {
    color: #17243A;
}
.hero {
    background: linear-gradient(120deg,#E5EEFF,#F1F5FF);
    border: 1px solid #D7E4FA;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 25px;
}
.hero-label {
    color: #2563EB;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}
.hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #17243A;
    margin-top: 8px;
}
.hero-description {
    color: #53647C;
    font-size: 15px;
}
.metric-card {
    background: white;
    border: 1px solid #E1E7F0;
    border-radius: 13px;
    padding: 18px;
    min-height: 105px;
}
.metric-number {
    font-size: 25px;
    font-weight: 800;
    color: #2563EB;
}
.metric-label {
    color: #65758B;
    font-size: 13px;
}
.document-card {
    background: white;
    border: 1px solid #E1E7F0;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 10px;
}
div[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid #E4E9F1;
    border-radius: 13px;
    padding: 15px;
}
.stButton button {
    border-radius: 9px;
    font-weight: 600;
}
.stButton button[kind="primary"] {
    background: #2563EB;
    border-color: #2563EB;
}
.stTextInput input, .stTextArea textarea {
    background: white;
    color: #17243A;
}
.footer {
    text-align: center;
    color: #8290A3;
    font-size: 12px;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)


# ---------------------- SESSION STATE ----------------------

defaults = {
    "documents": {},
    "messages": [],
    "conversations": [],
    "current_page": "Dashboard",
    "pending_question": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
knowledge_engine = KnowledgeEngine()

# ---------------------- PDF PROCESSING ----------------------


def extract_pdf(file):
    """Extract readable text from every PDF page, using OCR when needed."""
    pdf_bytes = file.getvalue()
    reader = PdfReader(io.BytesIO(pdf_bytes))
    rendered_pdf = pdfium.PdfDocument(pdf_bytes)

    pages = []

    def text_quality(text):
        """Estimate whether extracted text contains useful readable words."""
        text = re.sub(r"\s+", " ", text or "").strip()
        if not text:
            return 0.0

        words = re.findall(r"[A-Za-z]{2,}", text)
        total_chars = sum(not char.isspace() for char in text)
        if total_chars == 0:
            return 0.0

        letters = sum(char.isalpha() for char in text)
        word_ratio = min(len(words) / max(len(text.split()), 1), 1.0)
        letter_ratio = letters / total_chars
        return (0.65 * letter_ratio) + (0.35 * word_ratio)

    try:
        total_pages = min(len(reader.pages), len(rendered_pdf))

        for page_index in range(total_pages):
            page_number = page_index + 1

            try:
                native_text = reader.pages[page_index].extract_text() or ""
                native_text = re.sub(r"\s+", " ", native_text).strip()
            except Exception as error:
                print(f"Native extraction failed on page {page_number}: {error}")
                native_text = ""

            try:
                pdf_page = rendered_pdf[page_index]
                image = pdf_page.render(scale=3.0).to_pil()
                ocr_text = pytesseract.image_to_string(
                    image,
                    lang="eng",
                    config="--oem 3 --psm 3"
                )
                ocr_text = re.sub(r"\s+", " ", ocr_text).strip()
            except Exception as error:
                print(f"OCR failed on page {page_number}: {error}")
                ocr_text = ""

            native_quality = text_quality(native_text)
            ocr_quality = text_quality(ocr_text)

            if ocr_text and (
                ocr_quality > native_quality + 0.03
                or (len(native_text) < 80 and len(ocr_text) > len(native_text))
            ):
                final_text = ocr_text
                extraction_method = "OCR"
            else:
                final_text = native_text
                extraction_method = "native text"

            if final_text:
                pages.append({
                    "page": page_number,
                    "text": final_text,
                    "method": extraction_method
                })

            print(
                f"PDF page {page_number}/{total_pages}: "
                f"{len(final_text)} characters using {extraction_method}"
            )

        print("TOTAL PDF PAGES:", len(reader.pages))
        print("EXTRACTED PAGES:", len(pages))

    finally:
        rendered_pdf.close()

    return pages

def split_into_chunks(pages, chunk_size=180, overlap=35):
    chunks = []

    for page in pages:
        words = page["text"].split()

        for start in range(0, len(words), chunk_size - overlap):
            part = words[start:start + chunk_size]

            if part:
                chunks.append({
                    "text": " ".join(part),
                    "page": page["page"]
                })

    return chunks


def add_document(uploaded_file):
    name = uploaded_file.name

    if name in st.session_state.documents:
        return False, f"{name} is already uploaded."

    try:
        pages = extract_pdf(uploaded_file)

        if not pages:
            return False, f"No extractable text found in {name}."

        chunks = split_into_chunks(pages)

        st.session_state.documents[name] = {
            "pages": pages,
            "chunks": chunks,
            "size": len(uploaded_file.getvalue())
        }

        return True, f"{name} uploaded successfully."

    except Exception as error:
        return False, f"Could not read {name}: {error}"


# ---------------------- QUESTION ANSWERING ----------------------



def answer_question(question, mode):

    # General Knowledge Mode
    if mode == "General Knowledge":
        result = knowledge_engine.search(question)

        if result:
            return result["answer"], [], result["confidence"]

        return (
            "I couldn't find a sufficiently relevant answer "
            "in my current knowledge base.",
            [],
            0
        )

    # PDF Question Answering Mode
    sentences = []

    for document_name, document in st.session_state.documents.items():
        for page in document["pages"]:

            page_text = re.sub(r"\s+", " ", page["text"]).strip()

            page_sentences = re.split(
                r'(?<=[.!?])\s+',
                page_text
            )

            for sentence in page_sentences:
                sentence = sentence.strip()

                if len(sentence.split()) >= 5:
                    sentences.append({
                        "text": sentence,
                        "page": page["page"],
                        "document": document_name
                    })

    if not sentences:
        return "Please upload a PDF containing readable text.", [], 0

    try:
        corpus = [item["text"] for item in sentences]

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        vectors = vectorizer.fit_transform(corpus + [question])

        scores = cosine_similarity(
            vectors[-1],
            vectors[:-1]
        ).flatten()

        best_indices = scores.argsort()[::-1][:4]

        relevant = []

        for index in best_indices:
            if scores[index] >= 0.03:
                item = sentences[index].copy()
                item["score"] = float(scores[index])
                relevant.append(item)

        if not relevant:
            return (
                "I couldn't find relevant information in your PDFs. "
                "Try asking the question using terms from the document.",
                [],
                0
            )

        answer = "### Answer\n\n"

        for item in relevant:
            answer += f"- {item['text']}\n"

        answer += "\n**Sources**\n"

        seen_sources = set()

        for item in relevant:
            source = (item["document"], item["page"])

            if source not in seen_sources:
                answer += f"- {item['document']} | Page {item['page']}\n"
                seen_sources.add(source)

        return answer, relevant, relevant[0]["score"]

    except ValueError:
        return (
            "The uploaded documents do not contain enough searchable text.",
            [],
            0
        )


# ---------------------- SIDEBAR ----------------------

with st.sidebar:
    st.markdown("## 📘 NEXA")
    st.caption("NLP KNOWLEDGE ASSISTANT")
    st.divider()

    st.markdown("### Navigation")

    pages = ["Dashboard", "Chat Assistant", "My Documents", "Chat History"]

    for page in pages:
        if st.button(
            page,
            use_container_width=True,
            type="primary" if st.session_state.current_page == page else "secondary"
        ):
            st.session_state.current_page = page
            st.rerun()

    st.divider()
    st.markdown("### Upload documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload text-based or scanned PDF documents. Scanned pages are processed with OCR."
    )

    if uploaded_files:
        if st.button("Process uploaded PDFs", type="primary", use_container_width=True):
            for file in uploaded_files:
                success, message = add_document(file)

                if success:
                    st.success(message)
                else:
                    st.warning(message)

    st.divider()
    st.caption("Powered by Python, Streamlit and Scikit-learn")
    st.caption("PDF retrieval using TF-IDF and cosine similarity")


# ---------------------- HEADER ----------------------

st.markdown("""
<div class="hero">
    <div class="hero-label">ARTIFICIAL INTELLIGENCE PROJECT</div>
    <div class="hero-title">Nexa Knowledge Assistant</div>
    <div class="hero-description">
        Upload documents, explore their contents and retrieve relevant
        information through natural language questions.
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------- DASHBOARD ----------------------

if st.session_state.current_page == "Dashboard":

    total_documents = len(st.session_state.documents)
    total_pages = sum(
        len(doc["pages"])
        for doc in st.session_state.documents.values()
    )
    total_questions = sum(
        1 for message in st.session_state.messages
        if message["role"] == "user"
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-number">{total_documents}</div><div class="metric-label">Uploaded documents</div></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-number">{total_pages}</div><div class="metric-label">PDF pages processed</div></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-number">{total_questions}</div><div class="metric-label">Questions asked this session</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("### Welcome to your workspace")

    st.write(
        "Nexa uses Natural Language Processing techniques to identify "
        "relevant passages from your uploaded PDF documents."
    )

    left, right = st.columns(2)

    with left:
        st.markdown("#### 📄 Document workspace")
        st.write("Upload multiple PDF files and process their text.")
        if st.button("Open My Documents", use_container_width=True):
            st.session_state.current_page = "My Documents"
            st.rerun()

    with right:
        st.markdown("#### 💬 Question answering")
        st.write("Ask questions and retrieve relevant document passages.")
        if st.button("Open Chat Assistant", use_container_width=True):
            st.session_state.current_page = "Chat Assistant"
            st.rerun()

    st.markdown("### Recent documents")

    if st.session_state.documents:
        for name, document in list(st.session_state.documents.items())[-5:]:
            st.markdown(
                f'<div class="document-card">📕 <b>{name}</b><br>'
                f'<small>{len(document["pages"])} pages · '
                f'{len(document["chunks"])} searchable passages</small></div>',
                unsafe_allow_html=True
            )
    else:
        st.info("No documents uploaded yet. Use the upload section in the sidebar to get started.")


# ---------------------- CHAT ASSISTANT ----------------------


elif st.session_state.current_page == "Chat Assistant":

    st.markdown("### 💬 Chat Assistant")
    st.write("Ask questions using general knowledge or your uploaded PDFs.")

    mode = st.radio(
        "Choose your answering mode:",
        ["General Knowledge", "PDF Documents"],
        horizontal=True
    )

    if mode == "General Knowledge":
        st.info("Ask questions about AI, NLP, programming and other topics in the built-in knowledge base.")

    elif mode == "PDF Documents":
        if not st.session_state.documents:
            st.warning("Upload a PDF from the sidebar before asking document-based questions.")
        else:
            st.success(f"{len(st.session_state.documents)} document(s) available for searching.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("View sources"):
                    for source in message["sources"]:
                        st.write(
                            f"**{source['document']} — Page {source['page']}**"
                        )

    question = st.chat_input("Type your question here...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        answer, sources, confidence = answer_question(question, mode)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "confidence": confidence,
            "mode": mode
        })

        st.rerun()



# ---------------------- DOCUMENT MANAGEMENT ----------------------

elif st.session_state.current_page == "My Documents":

    st.markdown("### My Documents")
    st.write("Manage your uploaded PDF files.")

    if not st.session_state.documents:
        st.info("No documents available. Upload PDFs using the sidebar.")

    else:
        for name, document in list(st.session_state.documents.items()):

            with st.container(border=True):

                col1, col2 = st.columns([4, 1])

                with col1:
                    st.markdown(f"**{name}**")

                    st.caption(
                        f"{len(document['pages'])} pages · "
                        f"{len(document['chunks'])} searchable passages · "
                        f"{document['size'] / 1024:.1f} KB"
                    )

                    with st.expander("Preview extracted text"):

                        for page in document["pages"]:
                            st.markdown(f"**Page {page['page']}**")
                            st.write(page["text"])
                            st.divider()

                with col2:
                    if st.button("Remove", key=f"remove_{name}"):
                        del st.session_state.documents[name]
                        st.rerun()

# ---------------------- CHAT HISTORY ----------------------

elif st.session_state.current_page == "Chat History":

    st.markdown("### 🕘 Chat History")
    st.write("Review questions and answers from this session.")

    if not st.session_state.messages:
        st.info("Your conversation history will appear here.")
    else:
        for index in range(0, len(st.session_state.messages), 2):
            user_message = st.session_state.messages[index]

            if user_message["role"] != "user":
                continue

            assistant_message = (
                st.session_state.messages[index + 1]
                if index + 1 < len(st.session_state.messages)
                else None
            )

            with st.expander(user_message["content"]):
                st.markdown("**Your question**")
                st.write(user_message["content"])

                if assistant_message:
                    st.markdown("**Assistant response**")
                    st.markdown(assistant_message["content"])

        if st.button("Clear conversation history"):
            st.session_state.messages = []
            st.rerun()


# ---------------------- FOOTER ----------------------

st.markdown(
    '<div class="footer">NEXA KNOWLEDGE ASSISTANT · ACADEMIC PROJECT · 2026–2027</div>',
    unsafe_allow_html=True
)
