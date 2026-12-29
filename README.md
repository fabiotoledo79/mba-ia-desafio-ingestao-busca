# Desafio MBA Engenharia de Software com IA - Full Cycle

Ingestão de um PDF no PostgreSQL + pgVector e busca semântica via CLI, com LangChain e Gemini.

## Pré-requisitos

- Python 3.12 ou 3.13 (o `psycopg-binary` fixado no `requirements.txt` não tem pacote para o 3.14)
- Docker e Docker Compose
- API Key do Google (https://aistudio.google.com/apikey)

## Configuração

Execute todos os comandos na raiz do projeto.

```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Preencha `GOOGLE_API_KEY` no `.env`. As demais variáveis já vêm com valores que funcionam com o `docker-compose.yml`.

## Execução

1. Subir o banco de dados:

```bash
docker compose up -d
```

2. Executar a ingestão do PDF:

```bash
python src/ingest.py
```

A ingestão leva pouco mais de um minuto: os chunks são enviados em dois lotes, com uma pausa entre eles, para respeitar o limite gratuito de 30.000 tokens por minuto do Gemini.

3. Rodar o chat:

```bash
python src/chat.py
```

Exemplo:

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

---

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Modelos

- Embeddings: `gemini-embedding-001`
- LLM: `gemini-3.5-flash-lite`

Ao trocar o modelo de embeddings, apague o volume do banco (`docker compose down -v`) e refaça a ingestão.
