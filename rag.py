from dotenv import load_dotenv
import os
import shutil
import re

from groq import Groq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==============================
# LOAD API KEY
# ==============================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)


# ==============================
# CLEAR OLD DATABASES
# ==============================

for db_path in ["./resume_db", "./jd_db"]:
    if os.path.exists(db_path):
        shutil.rmtree(db_path)
        print(f"Old DB cleared: {db_path}")


# ==============================
# LOAD PDFs
# ==============================

print("\nLoading PDFs...")

resume_loader = PyPDFLoader("dataset/resume.pdf")
jd_loader = PyPDFLoader("dataset/jd.pdf")

resume_docs = resume_loader.load()
jd_docs = jd_loader.load()


# ==============================
# FIX PDF SPACED TEXT
# ==============================

def fix_spaced_text(text):
    return re.sub(r'(?<=[A-Za-z]) (?=[A-Za-z])', '', text)


for doc in resume_docs:
    doc.page_content = fix_spaced_text(doc.page_content)


print("Resume text fixed!")
print(f"Resume pages: {len(resume_docs)}")
print(f"JD pages: {len(jd_docs)}")


# ==============================
# SPLIT DOCUMENTS SEPARATELY
# ==============================

print("\nSplitting documents...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

resume_chunks = splitter.split_documents(resume_docs)
jd_chunks = splitter.split_documents(jd_docs)

print(f"Resume chunks: {len(resume_chunks)}")
print(f"JD chunks: {len(jd_chunks)}")

print("\nResume chunk preview:")
print(resume_chunks[0].page_content[:200])


# ==============================
# CREATE EMBEDDINGS
# ==============================

print("\nCreating embeddings...")

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)


# ==============================
# CREATE SEPARATE VECTOR DATABASES
# ==============================

print("\nCreating Resume Vector DB...")

resume_db = Chroma.from_documents(
    documents=resume_chunks,
    embedding=embedding_model,
    persist_directory="./resume_db"
)

print(f"Resume vectors stored: {resume_db._collection.count()}")


print("\nCreating JD Vector DB...")

jd_db = Chroma.from_documents(
    documents=jd_chunks,
    embedding=embedding_model,
    persist_directory="./jd_db"
)

print(f"JD vectors stored: {jd_db._collection.count()}")


# ==============================
# CREATE SEPARATE RETRIEVERS
# ==============================

resume_retriever = resume_db.as_retriever(
    search_kwargs={"k": 2}
)

jd_retriever = jd_db.as_retriever(
    search_kwargs={"k": 2}
)

print("\nVector DB ready!")


# ==============================
# QUERY IMPROVEMENT
# ==============================

def improve_query(question):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """You are a search query optimizer.
                Convert the user's casual question into a better search query.
                The search is over a resume and job description document.
                Return ONLY the improved query. No explanation. No extra text."""
            },
            {
                "role": "user",
                "content": f"Convert this to a better search query: {question}"
            }
        ]
    )
    return response.choices[0].message.content.strip()


# ==============================
# FORMAT CHUNKS WITH SOURCE
# ==============================

def format_chunks(chunks, label):
    context = ""

    for i, chunk in enumerate(chunks):
        page = chunk.metadata.get("page", "Unknown")

        print(f"\n{label} Chunk {i + 1}")
        print(f"Page: {page}")
        print(chunk.page_content[:300])
        print("-" * 50)

        context += f"""
[{label} | Page: {page}]

{chunk.page_content}

"""

    return context


# ==============================
# ASK RAG FUNCTION
# ==============================

def ask_rag(question, history):
    # Get ALL resume content
    all_resume_content = "\n\n".join([
        chunk.page_content for chunk in resume_chunks
    ])

    # Search JD for relevant parts
    jd_results = jd_retriever.invoke(question)
    jd_context = "\n\n".join([
        chunk.page_content for chunk in jd_results
    ])

    # Build messages with history
    messages = [
        {
            "role": "system",
            "content": """You are a professional Job Fit Analyzer.
You have the COMPLETE resume of a candidate and a job description.
Answer questions based ONLY on what is written in the resume and JD.
Remember the conversation history to answer follow-up questions.
Do not hallucinate. If not found say 'Not mentioned in resume'."""
        },
        {
            "role": "user",
            "content": f"""COMPLETE CANDIDATE RESUME:
{all_resume_content}

JOB DESCRIPTION (relevant parts):
{jd_context}

Answer the questions based on above documents."""
        },
        {
            "role": "assistant",
            "content": "Understood! I have read the resume and JD. Ask me anything."
        }
    ]

    # Add conversation history
    for human, ai in history:
        messages.append({"role": "user", "content": human})
        messages.append({"role": "assistant", "content": ai})

    # Add current question
    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        temperature=0.2,
        messages=messages
    )

    return response.choices[0].message.content


def get_match_score():
    all_resume_content = "\n\n".join([
        chunk.page_content for chunk in resume_chunks
    ])
    
    all_jd_content = "\n\n".join([
        chunk.page_content for chunk in jd_chunks
    ])

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": """You are a Job Fit Analyzer.
Analyze the resume against the job description.
Return ONLY a JSON object. No explanation. No extra text.
Format:
{
  "overall_score": <number out of 100>,
  "technical_score": <number out of 100>,
  "experience_score": <number out of 100>,
  "education_score": <number out of 100>,
  "matched_skills": [<list of matching skills>],
  "missing_skills": [<list of missing skills>],
  "verdict": "<Strongly Recommended / Recommended / Needs Improvement / Not Suitable>",
  "summary": "<2 line summary>"
}"""
            },
            {
                "role": "user",
                "content": f"""RESUME:
{all_resume_content}

JOB DESCRIPTION:
{all_jd_content}

Analyze and return JSON only:"""
            }
        ]
    )
    return response.choices[0].message.content

print("\n🤖 Job Fit Analyzer Chatbot Ready!")
print("Ask anything about candidate or job fit.")
print("Type 'quit' to exit")
print("=" * 60)

conversation_history = []

while True:
    user_input = input("\nYou: ")

    if user_input.lower().strip() == "quit":
        print("Goodbye!")
        break

    # ADDED - special score command
    if user_input.lower().strip() == "score":
        print("\nAI: Analyzing match score...")
        import json
        raw = get_match_score()
        try:
            score_data = json.loads(raw)
            print("\n" + "=" * 50)
            print("📊 JOB FIT SCORE CARD")
            print("=" * 50)
            print(f"Overall Score    : {score_data['overall_score']}/100")
            print(f"Technical Score  : {score_data['technical_score']}/100")
            print(f"Experience Score : {score_data['experience_score']}/100")
            print(f"Education Score  : {score_data['education_score']}/100")
            print(f"Verdict          : {score_data['verdict']}")
            print(f"\nMatched Skills   : {', '.join(score_data['matched_skills'])}")
            print(f"\nMissing Skills   : {', '.join(score_data['missing_skills'])}")
            print(f"\nSummary          : {score_data['summary']}")
            print("=" * 50)
        except:
            print(raw)
        continue

    print("\nAI:")
    answer = ask_rag(user_input, conversation_history)
    print(answer)
    conversation_history.append((user_input, answer))
    print("=" * 60)