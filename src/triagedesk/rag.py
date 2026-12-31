import numpy as np
from pathlib import Path
from functools import lru_cache
from triagedesk.llm import embed

def load_articles() -> list[dict]:
    md_files = [file for file in Path("help_docs").glob("*.md")]
    articles = []
    for file in md_files:
        file_id = file.stem
        content = Path(file).read_text(encoding="utf-8").split("\n## ")[1:]
        for num, section in enumerate(content, start=1):
            articles.append({"id": f"{file_id}-{num}", "text": section})
    return articles

def cosine_similarity(a: list[float], b: list[float]) -> float:
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

all_articles = load_articles()
articles_embeddings = embed([article["text"] for article in all_articles])

@lru_cache
def load_article_vectors(ticket: str):
    ticket_embedding = embed(ticket)[0]
    return (ticket_embedding, articles_embeddings)

def find_articles(ticket: str, k: int = 3) -> list[dict]:
    (ticket_vector, article_vectors) = load_article_vectors(ticket)

    similarity_scores = []
    for article, vector in zip(all_articles, article_vectors):
        similarity_scores.append((article, cosine_similarity(ticket_vector, vector)))

    similarity_scores.sort(key=lambda x: x[1], reverse=True)
    return [{"id": article["id"], "text": article["text"], "score": score} for article, score in similarity_scores[:k]]


if __name__ == "__main__":
    for ticket in ["you took 49 euros from me", "I got a new phone and can't get in"]:
        print(f"\n{ticket}")
        for article in find_articles(ticket):
            print(f"  {article['score']:.3f}  {article['id']}  {article['text'].splitlines()[0]}")
    # print(cosine_similarity([0.9, 0.1], [0.8, 0.2]))   # about 0.99
    # print(cosine_similarity([0.9, 0.1], [0.1, 0.9]))   # about 0.22
    # articles = load_articles()
    # print(len(articles), "sections")
    # for article in articles:
    #     print(article["id"], "|", article["text"][:40])
