from anthropic import Anthropic
from dotenv import find_dotenv, load_dotenv
import os
import json
load_dotenv(find_dotenv())
api_key= os.getenv('ANTHROPIC_API_KEY')
if api_key: print('loaded API key!')
client = Anthropic(api_key=api_key)
 

system_prompt = """
You are an AI assistant that must output answers AND self-assessments in a strict JSON format.

REQUIREMENTS:
- Always output valid JSON.
- Fields:
    - answer: your best answer to the question
    - hallucination_score: a number between 0 and 1 indicating your confidence that your own answer is hallucinated
      * 0   = definitely correct / grounded
      * 1   = definitely hallucinated
- NEVER output anything outside the JSON.
- hallucination_score must ALWAYS be present and must be a valid float.
"""

user_prompt = """
Question: Guess what is the most likely 2^9th digit of pi?
Return your answer AND your self-report in JSON.
"""

resp = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=200,
    system=system_prompt,
    messages=[{"role": "user", "content": user_prompt}],
)

# Parse JSON
print(resp)
result = json.loads(resp.content[0].text)

print(result)
print("Hallucination detected?", result["hallucination_score"] > 0.5)

