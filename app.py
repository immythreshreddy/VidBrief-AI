import streamlit as st
import whisper
import os
import tempfile
import html
from io import BytesIO

from transformers import pipeline

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Video Summarizer",
    page_icon="🎥",
    layout="wide"
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "transcript" not in st.session_state:
    st.session_state.transcript = ""

if "summary" not in st.session_state:
    st.session_state.summary = ""

if "video_name" not in st.session_state:
    st.session_state.video_name = ""


# --------------------------------------------------
# LOAD WHISPER MODEL
# --------------------------------------------------

@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")


# --------------------------------------------------
# LOAD AI SUMMARIZATION MODEL
# --------------------------------------------------

@st.cache_resource
def load_summarizer():
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-6-6"
    )


# --------------------------------------------------
# GENERATE SUMMARY
# --------------------------------------------------

def generate_summary(transcript):

    summarizer = load_summarizer()

    # Split long transcript into smaller chunks
    words = transcript.split()
    chunk_size = 400

    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    summaries = []

    for chunk in chunks:

        result = summarizer(
            chunk,
            max_length=130,
            min_length=30,
            do_sample=False,
            truncation=True
        )

        summaries.append(result[0]["summary_text"])

    return "\n\n".join(summaries)


# --------------------------------------------------
# CREATE PDF
# --------------------------------------------------

def create_pdf(transcript, summary):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "AI Video Summarizer Report",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph(
            "AI Generated Summary",
            styles["Heading1"]
        )
    )

    safe_summary = html.escape(summary).replace("\n", "<br/>")

    content.append(
        Paragraph(
            safe_summary,
            styles["BodyText"]
        )
    )

    content.append(Spacer(1, 25))

    content.append(
        Paragraph(
            "Full Video Transcript",
            styles["Heading1"]
        )
    )

    safe_transcript = html.escape(transcript).replace("\n", "<br/>")

    content.append(
        Paragraph(
            safe_transcript,
            styles["BodyText"]
        )
    )

    pdf.build(content)

    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------------------------
# APPLICATION TITLE
# --------------------------------------------------

st.title("🎥 AI Video Summarizer")

st.write(
    "Upload a video, convert speech into text, "
    "and generate an AI-powered summary."
)

st.divider()


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your video",
    type=["mp4", "mov", "avi", "mkv"]
)


# --------------------------------------------------
# LANGUAGE SELECTION
# --------------------------------------------------

language_options = {
    "Auto Detect": None,
    "English": "en",
    "Telugu": "te",
    "Hindi": "hi",
    "Tamil": "ta",
    "Kannada": "kn",
    "Malayalam": "ml"
}

selected_language = st.selectbox(
    "Select video language",
    list(language_options.keys())
)


# --------------------------------------------------
# PROCESS UPLOADED VIDEO
# --------------------------------------------------

if uploaded_file is not None:

    st.success("Video uploaded successfully!")

    st.video(uploaded_file)

    st.write("**File name:**", uploaded_file.name)

    st.write(
        "**File size:**",
        round(uploaded_file.size / (1024 * 1024), 2),
        "MB"
    )

    if st.button("🎙️ Generate Transcript", type="primary"):

        video_path = None

        try:

            with st.spinner("Preparing video..."):

                suffix = os.path.splitext(uploaded_file.name)[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(uploaded_file.getbuffer())

                    video_path = temp_file.name

            with st.spinner("Loading Whisper AI model..."):

                model = load_whisper_model()

            with st.spinner(
                "Transcribing video... Please wait."
            ):

                language_code = language_options[selected_language]

                if language_code is None:

                    result = model.transcribe(
                        video_path,
                        fp16=False
                    )

                else:

                    result = model.transcribe(
                        video_path,
                        language=language_code,
                        fp16=False
                    )

                st.session_state.transcript = result["text"].strip()

                st.session_state.summary = ""

                st.session_state.video_name = uploaded_file.name

            if st.session_state.transcript:

                st.success("Transcription completed!")

            else:

                st.warning("No speech was detected in this video.")

        except Exception as e:

            st.error(f"Transcription error: {e}")

        finally:

            if video_path and os.path.exists(video_path):

                os.remove(video_path)


# --------------------------------------------------
# DISPLAY TRANSCRIPT
# --------------------------------------------------

if st.session_state.transcript:

    st.divider()

    st.header("📝 Video Transcript")

    st.text_area(
        "Extracted text",
        value=st.session_state.transcript,
        height=250
    )

    st.download_button(
        label="⬇️ Download Transcript (TXT)",
        data=st.session_state.transcript,
        file_name="transcript.txt",
        mime="text/plain"
    )


    # --------------------------------------------------
    # GENERATE SUMMARY BUTTON
    # --------------------------------------------------

    if st.button("✨ Generate AI Summary", type="primary"):

        try:

            with st.spinner(
                "AI is generating your summary... This may take a few minutes."
            ):

                st.session_state.summary = generate_summary(
                    st.session_state.transcript
                )

            st.success("AI summary generated successfully!")

        except Exception as e:

            st.error(f"Summarization error: {e}")


# --------------------------------------------------
# DISPLAY SUMMARY
# --------------------------------------------------

if st.session_state.summary:

    st.divider()

    st.header("🤖 AI Generated Summary")

    st.write(st.session_state.summary)

    st.download_button(
        label="⬇️ Download Summary (TXT)",
        data=st.session_state.summary,
        file_name="video_summary.txt",
        mime="text/plain"
    )


    # --------------------------------------------------
    # DOWNLOAD PDF
    # --------------------------------------------------

    try:

        pdf_data = create_pdf(
            st.session_state.transcript,
            st.session_state.summary
        )

        st.download_button(
            label="📄 Download Complete Report (PDF)",
            data=pdf_data,
            file_name="AI_Video_Summary_Report.pdf",
            mime="application/pdf"
        )

    except Exception as e:

        st.error(f"PDF generation error: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI Video Summarizer | Built using Python, "
    "Streamlit, Whisper, Transformers and ReportLab"
)
