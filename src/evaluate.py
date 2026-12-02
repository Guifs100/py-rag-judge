import sys
from pydantic import BaseModel, Field
from src.config import GEMINI_JUDGE_MODEL, generate_with_retry, get_genai_client
from src.rag_pipeline import add_game_document, analyze_game_rag, list_game_documents


class JudgeReviewEvaluation(BaseModel):
    faithfulness: int = Field(
        description="Nota de 1 a 5. A resposta usa EXCLUSIVAMENTE fatos das descrições/reviews recuperados, sem alucinar?"
    )
    relevance: int = Field(
        description="Nota de 1 a 5. A resposta responde diretamente e de forma útil à pergunta do jogador?"
    )
    sentiment_accuracy: int = Field(
        description="Nota de 1 a 5. O tom/sentimento da resposta condiz com os dados recuperados (ou 5 se for pergunta factual neutra)?"
    )
    is_approved: bool = Field(
        description="True se todas as notas forem maiores ou iguais a 4, False caso contrário."
    )
    reasoning: str = Field(
        description="Justificativa técnica apontando acertos, uso correto das fontes ou eventuais alucinações."
    )


def judge_game_analysis(question: str, context: str, answer: str) -> JudgeReviewEvaluation:
    genai_client = get_genai_client()
    judge_prompt = f"""
    Você é um auditor rigoroso de sistemas RAG para jogos digitais.
    Avalie se a resposta gerada é 100% fiel às descrições e reviews recuperados, se responde bem à pergunta e se respeita o sentimento dos dados.

    [Pergunta do Jogador]: {question}
    [Contexto Recuperado (Descrições e Reviews)]:
    {context}

    [Resposta Gerada pelo RAG]:
    {answer}
    """

    result = generate_with_retry(
        client=genai_client,
        model=GEMINI_JUDGE_MODEL,
        contents=judge_prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": JudgeReviewEvaluation,
            "temperature": 0.0,
        },
    )
    return JudgeReviewEvaluation.model_validate_json(result.text)


def run_evaluation_cycle(question: str) -> None:
    print("\nConsultando base vetorial e gerando resposta...")
    rag_output = analyze_game_rag(question)

    print("Auditando resposta com LLM-as-a-Judge...")
    evaluation = judge_game_analysis(
        question=rag_output["question"],
        context=rag_output["context"],
        answer=rag_output["answer"],
    )

    status = "APROVADO" if evaluation.is_approved else "REPROVADO"
    origin = "WEB FALLBACK (Steam/Wikipedia -> Salvo no ChromaDB)" if rag_output["used_web_fallback"] else "BASE LOCAL (ChromaDB)"
    sources_str = ", ".join(rag_output["sources"])

    print("\n" + "=" * 72)
    print(f"PERGUNTA: {question}")
    print(f"ORIGEM DOS DADOS: {origin} | Fontes: [{sources_str}]")
    print("-" * 72)
    print(f"[CONTEXTO RECUPERADO]:\n{rag_output['context']}")
    print("-" * 72)
    print(f"[RESPOSTA DO RAG]:\n{rag_output['answer']}")
    print("-" * 72)
    print(
        f"[VEREDITO DO JUIZ: {status}]\n"
        f"  - Fidelidade (Anti-alucinação): {evaluation.faithfulness}/5\n"
        f"  - Relevância:                   {evaluation.relevance}/5\n"
        f"  - Precisão de Sentimento:       {evaluation.sentiment_accuracy}/5\n"
        f"  - Justificativa: {evaluation.reasoning}"
    )
    print("=" * 72)


def run_default_tests() -> None:
    default_questions = [
        "O jogo Stardew Valley tem sistema de stamina?",
        "Quais são os pontos fortes e fracos apontados nos reviews de Hollow Knight?",
        "O que é o jogo Terraria e como são as avaliações dele na Steam?",
    ]
    for question in default_questions:
        run_evaluation_cycle(question)


def handle_add_document() -> None:
    print("\n--- Adicionar Descrição ou Review de Jogo ---")
    game = input("Nome do jogo (ex: Baldur's Gate 3): ").strip()
    if not game:
        print("Operação cancelada: nome do jogo vazio.")
        return

    type_choice = input("Tipo de dado [1 - Descrição do jogo | 2 - Review/Opinião]: ").strip()
    doc_type = "descricao" if type_choice == "1" else "review"

    text = input("Conteúdo do texto: ").strip()
    if not text:
        print("Operação cancelada: texto vazio.")
        return

    doc_id = add_game_document(game=game, doc_type=doc_type, text=text)
    print(f"\nSalvo com sucesso no ChromaDB! (ID: {doc_id} | Tipo: {doc_type})")


def handle_list_documents() -> None:
    docs = list_game_documents()
    print(f"\n--- Base de Conhecimento Vetorial ({len(docs)} registros) ---")
    for item in docs:
        print(f"• [{item['id']}] [{item['doc_type'].upper()}] ({item['game']} - {item['source']}):")
        print(f"  {item['text']}\n")
    print("-" * 72)


def interactive_menu() -> None:
    while True:
        print("\n" + "=" * 54)
        print("  PY-RAG-JUDGE | RAG Híbrido (Local + Web) & Juiz")
        print("=" * 54)
        print("1. Perguntar sobre um jogo (Busca Local -> Fallback Web)")
        print("2. Adicionar Descrição ou Review manualmente")
        print("3. Listar Descrições e Reviews na base")
        print("4. Rodar bateria de testes padrão (inclui teste Web)")
        print("0. Sair")
        print("-" * 54)

        choice = input("Escolha uma opção > ").strip()

        if choice == "1":
            question = input("\nDigite sua pergunta sobre algum jogo > ").strip()
            if question:
                run_evaluation_cycle(question)
        elif choice == "2":
            handle_add_document()
        elif choice == "3":
            handle_list_documents()
        elif choice == "4":
            run_default_tests()
        elif choice == "0":
            print("Encerrando o py-rag-judge...")
            break
        else:
            print("Opção inválida. Escolha entre 0 e 4.")


if __name__ == "__main__":
    if "--batch" in sys.argv:
        run_default_tests()
    else:
        interactive_menu()
