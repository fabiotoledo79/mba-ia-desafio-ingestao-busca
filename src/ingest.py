import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")

# O nível gratuito do Gemini limita os embeddings a 30.000 tokens por minuto,
# por isso os chunks são enviados em lotes, com uma pausa entre eles.
BATCH_SIZE = 35
BATCH_PAUSE_SECONDS = 61

def ingest_pdf():
    for name in ("GOOGLE_API_KEY", "GOOGLE_EMBEDDING_MODEL", "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME", "PDF_PATH"):
        if not os.getenv(name):
            raise SystemExit(f"Variável de ambiente {name} não definida.")

    documents = PyPDFLoader(PDF_PATH).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    store = PGVector(
        embeddings=GoogleGenerativeAIEmbeddings(model=os.environ["GOOGLE_EMBEDDING_MODEL"], transport="rest"),
        collection_name=os.environ["PG_VECTOR_COLLECTION_NAME"],
        connection=os.environ["DATABASE_URL"],
        use_jsonb=True,
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        if start:
            print(f"{start}/{len(chunks)} chunks armazenados. Aguardando o limite por minuto do Gemini...")
            time.sleep(BATCH_PAUSE_SECONDS)

        batch = chunks[start:start + BATCH_SIZE]
        # IDs fixos: executar a ingestão novamente atualiza os chunks em vez de duplicá-los.
        store.add_documents(batch, ids=[f"chunk-{start + i}" for i in range(len(batch))])

    print(f"Ingestão concluída: {len(chunks)} chunks armazenados.")


if __name__ == "__main__":
    ingest_pdf()
