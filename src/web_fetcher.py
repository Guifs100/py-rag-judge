import re
import httpx

HEADERS = {"User-Agent": "py-rag-judge/1.0 (Educational RAG Project)"}


def _clean_html(raw_html: str) -> str:
    return re.sub(r"<[^<]+?>", " ", raw_html).strip()


def fetch_from_steam(game_name: str) -> list[dict]:
    """Busca descrição oficial e veredito real de reviews na API pública da Steam."""
    documents = []
    try:
        search_url = "https://store.steampowered.com/api/storesearch/"
        search_resp = httpx.get(
            search_url,
            params={"term": game_name, "l": "portuguese", "cc": "BR"},
            headers=HEADERS,
            timeout=10.0,
        )
        items = search_resp.json().get("items", [])
        if not items:
            return []

        app_id = items[0]["id"]
        official_name = items[0]["name"]

        # 1. Detalhes e Descrição do Jogo
        details_resp = httpx.get(
            "https://store.steampowered.com/api/appdetails",
            params={"appids": app_id, "l": "portuguese", "cc": "BR"},
            headers=HEADERS,
            timeout=10.0,
        )
        app_data = details_resp.json().get(str(app_id), {}).get("data", {})
        if app_data:
            short_desc = _clean_html(app_data.get("short_description", ""))
            genres = ", ".join(g["description"] for g in app_data.get("genres", []))
            price = app_data.get("price_overview", {}).get("final_formatted", "Gratuito / Não informado")
            release_date = app_data.get("release_date", {}).get("date", "Desconhecida")

            documents.append({
                "game": official_name,
                "doc_type": "descricao",
                "source": f"Steam Store (AppID {app_id})",
                "text": (
                    f"[{official_name} - Descrição Oficial Steam] {short_desc} "
                    f"Gêneros: {genres}. Lançamento: {release_date}. Preço atual BR: {price}."
                ),
            })

        # 2. Resumo Real das Avaliações da Comunidade Steam
        reviews_resp = httpx.get(
            f"https://store.steampowered.com/appreviews/{app_id}",
            params={"json": 1, "language": "brazilian", "num_per_page": 3},
            headers=HEADERS,
            timeout=10.0,
        )
        reviews_data = reviews_resp.json()
        summary = reviews_data.get("query_summary", {})
        user_reviews = [r.get("review", "")[:350] for r in reviews_data.get("reviews", []) if r.get("review")]

        if summary:
            review_desc = summary.get("review_score_desc", "Sem classificação")
            total_pos = summary.get("total_positive", 0)
            total_neg = summary.get("total_negative", 0)
            sample_opinions = " | ".join(user_reviews)

            documents.append({
                "game": official_name,
                "doc_type": "review",
                "source": f"Steam Reviews (AppID {app_id})",
                "text": (
                    f"[{official_name} - Reviews Reais Steam] Classificação geral: {review_desc} "
                    f"({total_pos} positivas vs {total_neg} negativas). "
                    f"Amostra de comentários de jogadores: {sample_opinions}"
                ),
            })
    except Exception as exc:
        print(f"[Aviso Web Fetcher - Steam] Falha ao consultar '{game_name}': {exc}")

    return documents


def fetch_from_wikipedia(game_name: str) -> list[dict]:
    """Busca resumo enciclopédico na API da Wikipedia (PT-BR com fallback EN)."""
    for lang in ("pt", "en"):
        try:
            search_resp = httpx.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": f"{game_name} video game",
                    "format": "json",
                    "srlimit": 1,
                },
                headers=HEADERS,
                timeout=10.0,
            )
            results = search_resp.json().get("query", {}).get("search", [])
            if not results:
                continue

            page_title = results[0]["title"]
            summary_resp = httpx.get(
                f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{page_title}",
                headers=HEADERS,
                timeout=10.0,
            )
            if summary_resp.status_code == 200:
                extract = summary_resp.json().get("extract", "")
                if extract:
                    return [{
                        "game": page_title,
                        "doc_type": "descricao",
                        "source": f"Wikipedia ({lang.upper()})",
                        "text": f"[{page_title} - Enciclopédia Wikipedia] {extract}",
                    }]
        except Exception as exc:
            print(f"[Aviso Web Fetcher - Wikipedia {lang}] Falha: {exc}")

    return []


def search_reliable_game_sources(game_name: str) -> list[dict]:
    """Combina resultados da Steam Store e Wikipedia para um jogo."""
    results = fetch_from_steam(game_name)
    if not results:
        results = fetch_from_wikipedia(game_name)
    return results
