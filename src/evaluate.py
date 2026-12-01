from pydantic import BaseModel, Field
from src.config import get_genai_client
from src.rag_pipeline import responder_rag

class AvaliacaoJuiz(BaseModel):
    fidelidade: int = Field(description="Nota de 1 a 5. A resposta usa APENAS fatos do contexto?")
    relevancia: int = Field(description="Nota de 1 a 5. A resposta resolve a pergunta do usuário?")
    justificativa: str = Field(description="Explicação objetiva para as notas.")

def julgar_resposta(pergunta: str, contexto: str, resposta: str) -> AvaliacaoJuiz:
    genai_client = get_genai_client()
    prompt_juiz = f"""
    Você é um avaliador rigoroso de sistemas RAG. Avalie a resposta gerada com base no contexto recuperado e na pergunta.

    [Pergunta]: {pergunta}
    [Contexto Recuperado]: {contexto}
    [Resposta Gerada]: {resposta}
    """

    resultado = genai_client.models.generate_content(
        model="gemini-2.5-pro",
        contents=prompt_juiz,
        config={
            "response_mime_type": "application/json",
            "response_schema": AvaliacaoJuiz,
            "temperature": 0.0,
        },
    )
    return AvaliacaoJuiz.model_validate_json(resultado.text)

if __name__ == "__main__":
    perguntas_teste = [
        "Qual o prazo para pedir reembolso?",
        "Vocês atendem aos sábados?"
    ]

    for p in perguntas_teste:
        saida = responder_rag(p)
        nota = julgar_resposta(saida["pergunta"], saida["contexto"], saida["resposta"])

        print(f"\nPergunta: {p}")
        print(f"Resposta: {saida['resposta']}")
        print(f"Notas -> Fidelidade: {nota.fidelidade}/5 | Relevância: {nota.relevancia}/5")
        print(f"Motivo: {nota.justificativa}")
        print("-" * 60)
