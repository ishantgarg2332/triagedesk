from pydantic import BaseModel
from dotenv import load_dotenv
import litellm

load_dotenv()

MODEL_NAME = "gemini/gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini/gemini-embedding-001"

def embed(texts: list[str]) -> list[list[float]]:
    response = litellm.embedding(
        model=EMBEDDING_MODEL,
        input=texts,
        timeout=30,
        num_retries=2,
    )
    return [item["embedding"] for item in response["data"]]

def ask(system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
    response = litellm.completion(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        timeout=30,
        num_retries=2,
        response_format=schema
    )
    return schema.model_validate_json(response['choices'][0]['message']['content'])

if __name__ == "__main__":
    pass
