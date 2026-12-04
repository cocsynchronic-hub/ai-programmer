
import os
import glob
import openai
from pinecone import Pinecone, ServerlessSpec
from typing import List

# Initialize OpenAI and Pinecone clients
client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

# Constants
INDEX_NAME = "test1"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini-2024-07-18"


def create_pinecone_index():
    """Create a regular Pinecone vector index if it does not exist."""

    if not pc.has_index(INDEX_NAME):
        print(f"Creating Pinecone index: {INDEX_NAME}")

        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print("Pinecone index created successfully!")
    else:
        print(f"Pinecone index already exists: {INDEX_NAME}")

    print(pc.describe_index(INDEX_NAME))


def load_documents():
    """Load all text documents from the letters directory."""

    documents = []
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print(script_dir)

    path = os.path.join(script_dir, "letters", "*.txt")
    files = glob.glob(path)

    for file_path in files:
        print(file_path)

        with open(file_path, 'r', encoding='utf-8',
                  errors='replace') as file:
            content = file.read()
            documents.append({
                "content": content,
                "metadata": {"source": file_path}
            })

    print(f"Found {len(documents)} letters")
    return documents


def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into smaller chunks for better processing."""

    chunks = []

    for doc in documents:
        content = doc["content"]
        metadata = doc["metadata"]

        for i in range(0, len(content), chunk_size - chunk_overlap):
            if i > 0:
                start = i - chunk_overlap
            else:
                start = 0

            chunk_content = content[start:start + chunk_size]

            if chunk_content:
                chunks.append({
                    "content": chunk_content,
                    "metadata": metadata
                })

    return chunks


def get_embeddings(texts: List[str]):
    """Generate embeddings for a list of texts using OpenAI."""

    response = client.embeddings.create(
        input=texts,
        model=EMBEDDING_MODEL
    )

    return [embedding.embedding for embedding in response.data]


def embed_documents(chunks, namespace):
    """Embed documents and store them in Pinecone."""

    index = pc.Index(INDEX_NAME)

    batch_size = 100

    for i in range(0, len(chunks), batch_size):
        chunk_batch = chunks[i:i + batch_size]

        texts = [chunk["content"] for chunk in chunk_batch]

        embeddings = get_embeddings(texts)

        vectors = []

        for j, embedding in enumerate(embeddings):
            vectors.append({
                "id": f"chunk_{i + j}",
                "values": embedding,
                "metadata": chunk_batch[j]["metadata"]
            })

        index.upsert(vectors=vectors, namespace=namespace)

        print(f"Uploaded {len(vectors)} vectors to Pinecone")


def search_documents(query, namespace, top_k=5):
    """Search the vector store with the user query."""

    query_embedding = get_embeddings([query])[0]

    index = pc.Index(INDEX_NAME)

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
        include_values=False
    )

    docs_with_scores = []

    for match in results["matches"]:
        with open(
            match["metadata"]["source"],
            'r',
            encoding='utf-8',
            errors='replace'
        ) as f:
            content = f.read()

        docs_with_scores.append((content, match["score"]))

    return docs_with_scores


def ask_openai(query, documents):
    """Ask OpenAI a question with context from the documents."""

    context = "\n\n".join([doc for doc, _ in documents])

    messages = [
        {
            "role": "system",
            "content": (
                "Provide an answer to the user's query about Berkshire Hathaway. "
                "Documents from the Berkshire Hathaway shareholder meetings "
                "will be provided. Use those documents to best answer the question."
            )
        },
        {
            "role": "system",
            "content": f"Documents: {context}"
        },
        {
            "role": "user",
            "content": query
        }
    ]

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages
    )

    return response.choices[0].message.content


if __name__ == "__main__":

    # Step 1: Create Pinecone index if it does not exist
    create_pinecone_index()

    # Step 2: Load documents
    docs = load_documents()

    # Step 3: Split documents into chunks
    chunks = chunk_documents(docs)

    # Step 4: Upload document embeddings to Pinecone
    embed_documents(chunks, namespace="chunks")

    # Step 5: Write a query
    user_query = "When did Berkshire Hathaway purchase its first Coke stock?"

    # Step 6: Search Pinecone for similar chunks
    docs_and_scores = search_documents(
        query=user_query,
        namespace="chunks"
    )

    for _, score in docs_and_scores:
        print(f"Score: {score}")

    # Step 7: Send documents to OpenAI
    response = ask_openai(user_query, docs_and_scores)

    print(response)
