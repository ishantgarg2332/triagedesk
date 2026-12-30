from pydantic import BaseModel
from dotenv import load_dotenv
import litellm

load_dotenv()

MODEL_NAME = "gemini/gemini-3.5-flash-lite"

def ask(system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
    response = litellm.completion(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        timeout=30,
        retries=2,
        response_format=schema
    )
    return schema.model_validate_json(response['choices'][0]['message']['content'])

if __name__ == "__main__":
    pass
