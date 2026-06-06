"""
generate.py — Generate a grounded answer from retrieved context using a local LLM.

WHY THIS EXISTS:
Retrieval gives us relevant passages. Generation turns them into a coherent answer.
The key constraint: the answer should be grounded in the retrieved context,
not hallucinated from the model's pretraining weights.

We use google/flan-t5-base — a small (250M parameter) instruction-tuned model
that runs on CPU. Answer quality is modest compared to GPT-4, but the pipeline
architecture is identical. The model is a means to demonstrate the pattern.

WHY flan-t5 and not a raw GPT-style model?
Flan-T5 is instruction-tuned (fine-tuned to follow instructions), so it
responds better to "Answer this question based on the context:" prompts
than a base language model that would continue text instead of answering.
"""

from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re

MODEL_NAME = "google/flan-t5-base"

# Global model cache — load once, reuse across calls
# Loading the model takes ~5 seconds; caching avoids reloading per query
_model = None
_tokenizer = None


def load_model():
    """Load flan-t5-base from HuggingFace (cached locally after first download)."""
    global _model, _tokenizer
    if _model is None:
        print(f"Loading model '{MODEL_NAME}'... (first run downloads ~1GB, cached after)")
        _tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
        _model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
        _model.eval()  # Inference mode — disables dropout
        print("Model loaded.")
    return _model, _tokenizer


def build_prompt(query: str, context: str) -> str:
    """
    Build the prompt that will be fed to the LLM.

    WHY this structure?
    This is the most important design decision in a RAG system.
    The prompt must:
    1. Clearly separate context from the question (the model needs this boundary)
    2. Instruct the model to use the context, not its pretraining knowledge
    3. Instruct the model to say when it doesn't know (reduces hallucination)

    In production systems, prompt engineering is iterated extensively.
    This is directly analogous to what you did with MedGemma —
    the same principle, different domain.
    """
    prompt = f"""You are a biomedical research assistant. Answer the question based only on the provided context passages. If the context does not contain enough information to answer the question, say "The retrieved abstracts do not contain sufficient information to answer this question."

Context:
{context}

Question: {query}

Answer:"""
    return prompt


def generate_answer(prompt: str, max_new_tokens: int = 200) -> str:
    """
    Run the prompt through flan-t5 and return the generated answer.

    WHY max_new_tokens=200?
    Flan-T5 can produce repetitive output if unconstrained.
    200 tokens is enough for a concise factual answer (~150 words).
    """
    model, tokenizer = load_model()

    # Tokenise — convert text to token IDs the model understands
    inputs = tokenizer(
        prompt,
        return_tensors="pt",    # PyTorch tensors
        max_length=1024,        # T5's max input length
        truncation=True         # Truncate if context is too long
    )

    # Generate with no gradient tracking (inference only, saves memory)
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=max_new_tokens,
            num_beams=4,            # Beam search: explores 4 candidate sequences
            early_stopping=True,    # Stop when all beams hit EOS token
            no_repeat_ngram_size=3  # Prevents repetitive phrases
        )

    # Decode token IDs back to text
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer.strip()


def hallucination_check(answer: str, retrieved_docs: list[dict]) -> dict:
    """
    Simple hallucination check: verify whether key terms in the answer
    appear in the retrieved context.

    WHY this matters:
    This is the core reliability problem in RAG systems. A model can generate
    a fluent, confident-sounding answer that has no basis in the retrieved context.
    In biomedical applications (clinical decision support, drug target prioritisation),
    hallucinated outputs can mislead real decisions.

    This check is deliberately simple — a keyword overlap heuristic.
    Production systems use more sophisticated methods: NLI-based entailment models,
    citation verification, or LLM-as-judge evaluation. But the principle is the same
    as the hallucination categorisation work you did with MedGemma and radiologists.

    Returns a dict with:
        - grounded_terms: words in the answer found in retrieved context
        - unverified_terms: content words in the answer not found in any retrieved doc
        - grounding_score: fraction of content words that appear in context
        - verdict: simple pass/warn/fail label
    """
    # Combine all retrieved document text into one string for checking
    full_context = " ".join(doc["document"].lower() for doc in retrieved_docs)

    # Extract content words from the answer (skip stopwords and short words)
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "is", "are", "was", "were", "be", "been", "has", "have",
        "had", "that", "this", "it", "as", "by", "from", "not", "also", "which",
        "its", "their", "they", "these", "those", "can", "may", "will", "would",
        "could", "should", "such", "than", "more", "most", "very", "only", "both"
    }

    answer_words = re.findall(r'\b[a-zA-Z]{4,}\b', answer.lower())
    content_words = [w for w in answer_words if w not in stopwords]

    if not content_words:
        return {"verdict": "insufficient_answer", "grounding_score": 0.0}

    grounded = [w for w in content_words if w in full_context]
    unverified = list(set(content_words) - set(grounded))

    grounding_score = len(grounded) / len(content_words)

    if grounding_score >= 0.75:
        verdict = "PASS — answer appears grounded in retrieved context"
    elif grounding_score >= 0.5:
        verdict = "WARN — answer partially grounded; verify key claims"
    else:
        verdict = "FAIL — answer may be hallucinated; low overlap with retrieved context"

    return {
        "grounding_score": round(grounding_score, 3),
        "verdict": verdict,
        "unverified_terms": unverified[:10]  # Show first 10 for brevity
    }
