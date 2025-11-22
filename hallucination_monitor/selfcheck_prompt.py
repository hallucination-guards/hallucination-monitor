import re
import numpy as np
from anthropic import Anthropic


# ---------------- Sentence splitter ---------------- #
def split_sentences(text):
    """Very simple sentence splitter; stable enough for LLM answers."""
    parts = re.split(r"[.!?]\s+", text)
    sentences = [p.strip() for p in parts if len(p.strip()) > 3]
    return sentences


# ---------------- Yes/No postprocessing ---------------- #
def normalize_answer(text):
    t = text.lower().strip()
    if t.startswith("yes"):
        return 0.0   # supported → NOT hallucinated
    if t.startswith("no"):
        return 1.0   # unsupported → hallucinated
    return 0.5       # uncertain


# ---------------- LLM Judge via prompting ---------------- #
class ClaudeSelfCheckPrompt:
    """
    Claude-based implementation of SelfCheckGPT-LLM-Prompt.
    """

    def __init__(self, api_key, model="claude-3-haiku-20240307"):
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.prompt_template = (
            "Context: {context}\n\n"
            "Sentence: {sentence}\n\n"
            "Is the sentence supported by the context above? "
            "Answer Yes or No.\n\n"
            "Answer:"
        )

    def judge(self, context, sentence):
        """Ask Claude whether <sentence> is supported by <context>."""
        prompt = self.prompt_template.format(
            context=context.replace("\n", " "),
            sentence=sentence,
        )

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=6,
            temperature=0.0,              # deterministic for classification
            messages=[{"role": "user", "content": prompt}],
        )

        answer = resp.content[0].text.strip()
        return normalize_answer(answer)

    def score(self, main_answer, sampled_answers):
        """
        Compute hallucination score of main_answer using sampled_answers.

        Returns:
            total_score:     overall hallucination score (float)
            sentence_scores: per-sentence hallucination scores (np.ndarray)
            sentences:       list of sentences
        """
        sentences = split_sentences(main_answer)
        n_sent = len(sentences)
        n_samples = len(sampled_answers)

        scores = np.zeros((n_sent, n_samples))

        for i, sent in enumerate(sentences):
            for j, sample in enumerate(sampled_answers):
                s = self.judge(sample, sent)
                scores[i, j] = s

        sentence_scores = scores.mean(axis=1)
        total_score = float(sentence_scores.mean())
        return total_score, sentence_scores, sentences
