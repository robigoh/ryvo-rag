import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
c = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["GROQ_API_KEY"])
for m in sorted(c.models.list().data, key=lambda m: m.id):
    print(m.id)
