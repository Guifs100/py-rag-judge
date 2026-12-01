from src.config import get_chroma_client, get_genai_client

COLLECTION_NAME = "base_conhecimento"

def ingerir_dados_iniciais():
    chroma = get_chroma_client()
    collection = chroma.get_or_create_collection(name=COLLECTION_NAME)

    # Evita duplicar dados se já houver registros
    if collection.count() > 0:
        return collection

    documentos = [
        "A política de reembolso permite devoluções em até 30 dias após a compra, desde que o produto esteja lacrado.",
        "O suporte técnico funciona de segunda a sexta, das 08h às 18h, pelo canal suporte@empresa.com.",
        "Planos corporativos incluem gerente de conta dedicado e SLA de resposta de até 2 horas."
    ]
    collection.add(
        documents=documentos,
        ids=[f"doc_{i}" for i in range(len(documentos))]
    )
    return collection

def responder_rag(pergunta: str) -> dict:
    genai_client = get_genai_client()
    collection = ingerir_dados_iniciais()

    resultados = collection.query(query_texts=[pergunta], n_results=2)
    contexto = "\n".join(resultados["documents"][0])

    prompt = f"""
    Responda à pergunta usando APENAS o contexto abaixo. Se a resposta não estiver no contexto, diga que não sabe.

    Contexto:
    {contexto}

    Pergunta: {pergunta}
    """
    resposta = genai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return {
        "pergunta": pergunta,
        "contexto": contexto,
        "resposta": resposta.text
    }
