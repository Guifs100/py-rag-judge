import uuid
from pydantic import BaseModel, Field
from src.config import (
    GEMINI_RAG_MODEL,
    GeminiEmbeddingFunction,
    generate_with_retry,
    get_chroma_client,
    get_genai_client,
)
from src.web_fetcher import search_reliable_game_sources

COLLECTION_NAME = "real_games_kb"


class QueryRoutingDecision(BaseModel):
    game_name: str = Field(description="Nome do jogo identificado na pergunta do usuário, ou vazio se nenhum.")
    local_context_is_sufficient: bool = Field(
        description="True se o contexto local já contém dados sobre esse jogo e responde à pergunta; False se o jogo não está no contexto ou faltam dados."
    )


def _get_games_collection():
    chroma_client = get_chroma_client()
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=GeminiEmbeddingFunction(),
    )


def seed_initial_games():
    collection = _get_games_collection()

    if collection.count() > 0:
        return collection

    initial_docs = [
        {
            "id": "sdv_desc_01",
            "game": "Stardew Valley",
            "doc_type": "descricao",
            "source": "Base Local Curada",
            "text": (
                "[Stardew Valley - Descrição] RPG de simulação de vida no campo desenvolvido por ConcernedApe (2016). "
                "O jogador herda uma fazenda abandonada e gerencia energia (stamina) e tempo diário para plantar, "
                "criar animais, minerar, pescar e socializar com moradores da Vila Pelicanos. Possui modo cooperativo "
                "para até 4 jogadores e amplo suporte a mods no PC."
            ),
        },
        {
            "id": "sdv_rev_01",
            "game": "Stardew Valley",
            "doc_type": "review",
            "source": "Base Local Curada",
            "text": (
                "[Stardew Valley - Review] Avaliação extremamente positiva. Jogadores destacam o ciclo viciante de "
                "progressão, trilha sonora relaxante e atualizações gratuitas constantes. A principal crítica de "
                "iniciantes é a barra de energia (stamina) curta nos primeiros dias, que esgota rápido ao limpar o terreno."
            ),
        },
        {
            "id": "hk_desc_01",
            "game": "Hollow Knight",
            "doc_type": "descricao",
            "source": "Base Local Curada",
            "text": (
                "[Hollow Knight - Descrição] Metroidvania de ação e aventura em 2D desenvolvido pela Team Cherry (2017). "
                "Ambientado no reino subterrâneo em ruínas de Hallownest, foca em exploração não linear, combate "
                "preciso com ferrão, sistema de amuletos (Charms) para personalizar habilidades e chefes desafiadores."
            ),
        },
        {
            "id": "hk_rev_01",
            "game": "Hollow Knight",
            "doc_type": "review",
            "source": "Base Local Curada",
            "text": (
                "[Hollow Knight - Review] Aclamado pela direção de arte desenhada à mão, trilha sonora melancólica e "
                "excelente custo-benefício. Alguns jogadores apontam alta curva de dificuldade e pontos de salvamento "
                "(bancos) distantes de certos chefes como pontos frustrantes."
            ),
        },
        {
            "id": "dst_desc_01",
            "game": "Don't Starve Together",
            "doc_type": "descricao",
            "source": "Base Local Curada",
            "text": (
                "[Don't Starve Together - Descrição] Expansão multiplayer independente de sobrevivência wilderness "
                "desenvolvida pela Klei Entertainment. Os jogadores precisam gerenciar fome, sanidade e vida ao longo "
                "de estações hostis, coletar recursos, construir bases e enfrentar chefes sazonais em cooperação."
            ),
        },
        {
            "id": "dst_rev_01",
            "game": "Don't Starve Together",
            "doc_type": "review",
            "source": "Base Local Curada",
            "text": (
                "[Don't Starve Together - Review] Muito elogiado para jogar em grupo com amigos, pela variedade de "
                "personagens únicos e eventos constantes. Críticas comuns mencionam que o jogo pune severamente "
                "novatos por não explicar suas mecânicas na interface."
            ),
        },
    ]

    collection.add(
        documents=[doc["text"] for doc in initial_docs],
        metadatas=[
            {"game": doc["game"], "doc_type": doc["doc_type"], "source": doc["source"]}
            for doc in initial_docs
        ],
        ids=[doc["id"] for doc in initial_docs],
    )
    return collection


def add_game_document(game: str, doc_type: str, text: str, source: str = "Input Manual") -> str:
    collection = seed_initial_games()
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    label = "Descrição" if doc_type == "descricao" else "Review"
    formatted_text = f"[{game} - {label}] {text}"

    collection.add(
        documents=[formatted_text],
        metadatas=[{"game": game, "doc_type": doc_type, "source": source}],
        ids=[doc_id],
    )
    return doc_id


def list_game_documents() -> list[dict]:
    collection = seed_initial_games()
    data = collection.get()
    items = []
    for doc_id, doc_text, metadata in zip(data["ids"], data["documents"], data["metadatas"]):
        items.append({
            "id": doc_id,
            "game": metadata.get("game", "Desconhecido"),
            "doc_type": metadata.get("doc_type", "geral"),
            "source": metadata.get("source", "Local"),
            "text": doc_text,
        })
    return items


def _check_if_web_fallback_needed(question: str, local_context: str) -> QueryRoutingDecision:
    genai_client = get_genai_client()
    routing_prompt = f"""
    Analise a pergunta do usuário e o contexto recuperado da base local de jogos.
    Identifique qual jogo está sendo perguntado e determine se o contexto local já possui informações sobre esse jogo para responder.

    [Contexto Local Recuperado]:
    {local_context}

    [Pergunta]: {question}
    """
    res = generate_with_retry(
        client=genai_client,
        model=GEMINI_RAG_MODEL,
        contents=routing_prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": QueryRoutingDecision,
            "temperature": 0.0,
        },
    )
    return QueryRoutingDecision.model_validate_json(res.text)


def analyze_game_rag(question: str, n_results: int = 3) -> dict:
    genai_client = get_genai_client()
    collection = seed_initial_games()

    # 1. Busca inicial no banco vetorial local
    query_results = collection.query(query_texts=[question], n_results=n_results)
    retrieved_docs = query_results["documents"][0] if query_results["documents"] else []
    retrieved_metas = query_results["metadatas"][0] if query_results["metadatas"] else []
    local_context = "\n\n".join(retrieved_docs)

    # 2. Corrective RAG: verifica se precisa buscar na internet (Steam / Wikipedia)
    routing = _check_if_web_fallback_needed(question, local_context)
    used_web_fallback = False
    sources_used = list({m.get("source", "Base Local") for m in retrieved_metas})

    if not routing.local_context_is_sufficient and routing.game_name:
        print(f"[Web Fallback] '{routing.game_name}' não encontrado localmente. Buscando na Steam/Wikipedia...")
        web_docs = search_reliable_game_sources(routing.game_name)

        if web_docs:
            used_web_fallback = True
            for item in web_docs:
                collection.add(
                    documents=[item["text"]],
                    metadatas=[{
                        "game": item["game"],
                        "doc_type": item["doc_type"],
                        "source": item["source"],
                    }],
                    ids=[f"web_{uuid.uuid4().hex[:8]}"],
                )

            # Re-consulta o ChromaDB agora enriquecido com os dados da web
            query_results = collection.query(query_texts=[question], n_results=n_results)
            retrieved_docs = query_results["documents"][0] if query_results["documents"] else []
            retrieved_metas = query_results["metadatas"][0] if query_results["metadatas"] else []
            local_context = "\n\n".join(retrieved_docs)
            sources_used = list({m.get("source", "Web") for m in retrieved_metas})

    # 3. Geração da resposta final ancorada no contexto
    prompt = f"""
    Você é um especialista em jogos. Responda à pergunta do jogador usando APENAS as descrições e reviews fornecidos no contexto abaixo.

    Regras:
    - Não invente mecânicas, preços ou opiniões fora do contexto.
    - Se a pergunta envolver avaliação/qualidade do jogo, classifique o sentimento como: POSITIVO, MISTO ou NEGATIVO.
    - Se mesmo após a busca não houver dados suficientes, diga claramente que não encontrou informações confiáveis.

    [Contexto Recuperado (Descrições e Reviews)]:
    {local_context}

    [Pergunta do Jogador]: {question}
    """

    response = generate_with_retry(
        client=genai_client,
        model=GEMINI_RAG_MODEL,
        contents=prompt,
    )

    return {
        "question": question,
        "context": local_context,
        "answer": response.text,
        "used_web_fallback": used_web_fallback,
        "sources": sources_used,
    }
