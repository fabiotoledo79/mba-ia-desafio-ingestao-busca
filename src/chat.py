from search import search_prompt

def main():
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("Faça sua pergunta (Ctrl+C para sair):\n")

    while True:
        try:
            question = input("PERGUNTA: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if not question:
            continue

        try:
            print(f"RESPOSTA: {chain.invoke(question)}\n\n---\n")
        except Exception as error:
            print(f"Erro ao responder: {error}\n")

if __name__ == "__main__":
    main()
