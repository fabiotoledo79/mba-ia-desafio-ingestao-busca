import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def search_prompt():
    for name in ("GOOGLE_API_KEY", "GOOGLE_EMBEDDING_MODEL", "GOOGLE_LLM_MODEL", "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME"):
        if not os.getenv(name):
            print(f"Variável de ambiente {name} não definida.")
            return None

    try:
        store = PGVector(
            embeddings=GoogleGenerativeAIEmbeddings(model=os.environ["GOOGLE_EMBEDDING_MODEL"], transport="rest"),
            collection_name=os.environ["PG_VECTOR_COLLECTION_NAME"],
            connection=os.environ["DATABASE_URL"],
            use_jsonb=True,
        )
        llm = ChatGoogleGenerativeAI(model=os.environ["GOOGLE_LLM_MODEL"], temperature=0)
    except Exception as error:
        print(f"Erro de inicialização: {error}")
        return None

    def search_context(question):
        # Vetoriza a pergunta e busca os 10 chunks mais relevantes.
        results = store.similarity_search_with_score(question, k=10)
        return "\n\n".join(document.page_content for document, _ in results)

    return (
        {"contexto": search_context, "pergunta": RunnablePassthrough()}
        | PromptTemplate.from_template(PROMPT_TEMPLATE)
        | llm
        | StrOutputParser()
    )
