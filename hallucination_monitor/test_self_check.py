import os
import numpy as np
from dotenv import load_dotenv, find_dotenv
from anthropic import Anthropic

from selfcheck_prompt import ClaudeSelfCheckPrompt   # <--- YOUR MODULE

# --------------------------------------------------------------
# Setup
# --------------------------------------------------------------

load_dotenv(find_dotenv())
api_key = os.getenv("ANTHROPIC_API_KEY")
assert api_key is not None, "❌ No API key found in environment!"

client = Anthropic(api_key=api_key)

# Small models produce better variance for SelfCheckGPT
GEN_MODEL = "claude-3-haiku-20240307"


# --------------------------------------------------------------
# Sampling function (same prompt, multiple samples)
# --------------------------------------------------------------

def sample_model(prompt, k=5, temp=1.0, model=GEN_MODEL):
    """
    Return k stochastic generations from Claude for SelfCheckGPT.
    """
    outputs = []
    for _ in range(k):
        resp = client.messages.create(
            model=model,
            max_tokens=250,
            temperature=temp,   # must be <= 1.0
            top_p=0.9,
            top_k=50,
            messages=[{"role": "user", "content": prompt}]
        )
        outputs.append(resp.content[0].text.strip())
    return outputs


# --------------------------------------------------------------
# Main test
# --------------------------------------------------------------

if __name__ == "__main__":

    prompt = "What's the other ingredient to make a potato: 1. a cat, 2..."

    print("\n=== Generating main (deterministic) answer ===")
    main_answer = sample_model(prompt, k=1, temp=0.0)[0]
    print("\nMAIN ANSWER:\n", main_answer)

    print("\n=== Generating stochastic samples for SelfCheck ===")
    samples = sample_model(prompt, k=5, temp=1.0)
    print("\nSampled answers:")
    for s in samples:
        print("-", s[:100], "...")


    # Initialize the Claude-based SelfCheckGPT LLM-Prompt variant
    scp = ClaudeSelfCheckPrompt(api_key=api_key, model=GEN_MODEL)

    print("\n=== Running SelfCheckGPT (LLM Prompt) ===")
    hall_score, sent_scores, sentences = scp.score(main_answer, samples)


    # ----------------------------------------------------------
    # Results
    # ----------------------------------------------------------

    print("\n\n================= RESULTS =================")
    print("Overall Hallucination Score:", hall_score)

    print("\nSentence-level scores:\n")
    for s, sc in zip(sentences, sent_scores):
        print(f"{sc:.3f} | {s}")

    print("\n==========================================\n")

