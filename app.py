import streamlit as st
from transformers import pipeline
from newspaper import Article
from bs4 import BeautifulSoup
import requests

# Must be first Streamlit command
st.set_page_config(page_title="AI Text Summarizer", layout="centered")

# Title
st.title("🤖 AI Text Summarizer")
st.markdown("Summarize articles or text into **concise sentences** using NLP magic ✨")

# Cache model to speed up loading
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_summarizer()

# Extract article text from URL
def extract_text_from_url(url):
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text
    except:
        try:
            response = requests.get(url)
            soup = BeautifulSoup(response.text, "html.parser")
            return " ".join([p.text for p in soup.find_all("p")])
        except Exception as e:
            st.error(f"Failed to extract article: {e}")
            return None

# Split text into chunks that fit within model's token limit
def chunk_text(text, max_tokens=900):
    """Split text into chunks based on sentences to stay within token limit."""
    # Rough estimate: 1 token ≈ 4 characters
    max_chars = max_tokens * 4
    
    # Split by sentences (simple approach)
    sentences = text.replace('!', '.').replace('?', '.').split('.')
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # If adding this sentence exceeds limit, start new chunk
        if len(current_chunk) + len(sentence) > max_chars:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence + "."
        else:
            current_chunk += " " + sentence + "."
    
    # Add the last chunk
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

# Summarization function with chunking support
def summarize_text(text, sentences=3):
    if not text.strip():
        return "No text provided."
    
    # Check if text needs to be chunked
    # BART can handle ~1024 tokens, we'll be conservative with 900
    chunks = chunk_text(text, max_tokens=900)
    
    if len(chunks) > 1:
        st.info(f"📄 Long text detected. Processing in {len(chunks)} chunks...")
    
    summaries = []
    max_length = 130 + (sentences * 20)
    min_length = 20 * sentences
    
    for i, chunk in enumerate(chunks):
        try:
            summary = summarizer(
                chunk, 
                max_length=max_length, 
                min_length=min(min_length, len(chunk.split()) // 2),  # Adjust min_length for small chunks
                do_sample=False,
                truncation=True  # Enable truncation as safety measure
            )[0]["summary_text"]
            summaries.append(summary)
        except Exception as e:
            st.warning(f"⚠️ Chunk {i+1} failed to summarize: {str(e)}")
            continue
    
    # Combine summaries from all chunks
    if not summaries:
        return "Failed to generate summary."
    
    # If we had multiple chunks, optionally summarize the combined summaries
    combined = " ".join(summaries)
    
    if len(chunks) > 1 and len(combined.split()) > max_length:
        try:
            final_summary = summarizer(
                combined,
                max_length=max_length,
                min_length=min_length,
                do_sample=False,
                truncation=True
            )[0]["summary_text"]
            return final_summary
        except:
            return combined  # Return combined summaries if final summarization fails
    
    return combined


# ---------------- UI Layout ----------------
option = st.radio("Choose input type:", ("Paste Text", "Enter URL"))

text_input = ""
if option == "Paste Text":
    text_input = st.text_area("Paste your article or paragraph here:", height=200)
else:
    url = st.text_input("Enter the article URL:")
    if url:
        text_input = extract_text_from_url(url)
        if text_input:
            st.success("✅ Article extracted successfully!")

sentences = st.slider("Summary Length (in sentences):", 1, 5, 3)

# Buttons in same row
col1, col2 = st.columns(2)
generate = col1.button("✨ Generate Summary")
clear = col2.button("🗑️ Clear Input")

if clear:
    st.rerun()  # Fixed: was st.experimental_rerun()

# ---------------- Summary Generation ----------------
if generate:
    if text_input:
        original_len = len(text_input.split())
        with st.spinner("Summarizing... Please wait ⏳"):
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
            summary = summarize_text(text_input, sentences)
        summary_len = len(summary.split())

        st.subheader("📝 Summary:")
        st.write(summary)

        st.markdown(f"**📊 Word Count:** Original = {original_len} | Summary = {summary_len}")
    else:
        st.warning("⚠️ Please provide text or a valid URL first!")

st.markdown("---")
st.caption("Built using Streamlit & Hugging Face Transformers 🚀")