from pathlib import Path

def load_articles() -> list[dict]:
    md_files = [file for file in Path("help_docs").glob("*.md")]
    articles = []
    for file in md_files:
        file_id = file.stem
        content = Path(file).read_text(encoding="utf-8").split("\n## ")[1:]
        for num, section in enumerate(content, start=1):
            articles.append({"id": f"{file_id}-{num}", "text": section})
    return articles


if __name__ == "__main__":
    articles = load_articles()
    print(len(articles), "sections")
    for article in articles:
        print(article["id"], "|", article["text"][:40])
