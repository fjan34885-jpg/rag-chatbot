import streamlit as st
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import fitz
import uuid

st.set_page_config(page_title="RAG Chatbot")
st.title("RAG Chatbot - Qdrant + Gemini + Memory")

GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
QDRANT_URL = st.secrets["QDRANT_URL"]
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
QDRANT_URL = st.secrets["QDRANT_URL"]
QDRANT_API_KEY = st.secrets["QDRANT_API_KEY"]

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
COLLECTION = "documents"

try:
    client.get_collection(COLLECTION)
except:
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE)
    )

def get_embedding(text):
    result = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768)
    )
    return result.embeddings[0].values

st.header("1. PDF Upload Karein")
uploaded_files = st.file_uploader("PDF select karein", type="pdf", accept_multiple_files=True)

if uploaded_files and st.button("Qdrant me Save Karein"):
    for pdf in uploaded_files:
        doc = fitz.open(stream=pdf.read(), filetype="pdf")
        for page in doc:
            text = page.get_text()
            if len(text.strip()) < 50:
                continue
            chunk = text[:2000]
            vector = get_embedding(chunk)
            client.upsert(
                collection_name=COLLECTION,
                points=[PointStruct(id=str(uuid.uuid4()), vector=vector, payload={"text": chunk, "source": pdf.name})]
            )
    st.success("Ho gaya! Data Qdrant me save ho gaya")

st.header("2. Chat Karein")
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Apna sawal likhein...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    q_vector = get_embedding(question)
    results = client.query_points(
    collection_name=COLLECTION,
    query=q_vector,
    limit=3,
    with_payload=True
).points
    context = "\n\n".join([r.payload["text"] for r in results])
    history = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-5:]])
    
    prompt = f"""Tum ek helpful assistant ho. Sirf neeche diye gaye Context aur Chat History se jawab do.

Chat History:
{history}

Context (PDFs se):
{context}

Naya Sawal: {question}
"""
    response = gemini_client.models.generate_content(
    model="gemini-2.0-flash",
    contents=prompt
)
    with st.chat_message("assistant"):
        st.write(response.text)
        st.caption("Source: " + ", ".join(set([r.payload.get("source","") for r in results])))
    st.session_state.messages.append({"role": "assistant", "content": response.text})
