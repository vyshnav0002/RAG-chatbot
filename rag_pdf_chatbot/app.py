from langchain_community.document_loaders import PyPDFLoader

# Load PDF
loader = PyPDFLoader("data/sample_ai_notes.pdf")

documents = loader.load()

#print(f"Total pages loaded: {len(documents)}")
#print(documents[0].page_content[:500])


from langchain_text_splitters import RecursiveCharacterTextSplitter


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

# print(f"Total chunks created: {len(chunks)}")
# print(chunks[0].page_content)
# print()
# print(chunks[1])
# print()
# print(chunks[2])


from langchain_community.embeddings import HuggingFaceEmbeddings


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


from langchain_community.vectorstores import FAISS


vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)



query = "What is machine learning?"
retrieved_docs = vectorstore.similarity_search(query, k=3)

# for i, doc in enumerate(retrieved_docs):
#     print(f"\nResult {i+1}:")
#     print(doc.page_content)


from langchain_community.llms import HuggingFacePipeline
#from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline


qa_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_length=512
)

llm = HuggingFacePipeline(pipeline=qa_pipeline)




from langchain_core.prompts import PromptTemplate


prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an AI assistant. Answer the question strictly using the context below.
If the answer is not present in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
)



from langchain_core.runnables import RunnablePassthrough

def generate_answer(question):
    docs = vectorstore.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    chain = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return chain.invoke({"context": context, "question": question})



import streamlit as st

st.set_page_config(page_title="RAG PDF Chatbot", layout="centered")
st.title("📄 RAG-based PDF Chatbot")

question = st.text_input("Ask a question about the PDF")

if st.button("Ask"):
    if question:
        with st.spinner("Thinking..."):
            answer = generate_answer(question)
        st.subheader("Answer")
        st.write(answer)
