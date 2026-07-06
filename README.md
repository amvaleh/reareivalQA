# Time-Aware Adaptive Retrieval-Augmented Generation for Open-Domain QA

This project is a small course implementation inspired by the ACL 2024 paper *RetrievalQA: Assessing Adaptive Retrieval-Augmented Generation for Short-form Open-Domain Question Answering*.

It compares three strategies:

1. No Retrieval
2. Always Retrieval
3. Adaptive Retrieval using a TA-ARE-style retrieval decision prompt

The goal is to decide when retrieval is necessary and to answer short open-domain questions with GroqCloud as the language model provider.

## Motivation

A retrieval-augmented system should not retrieve for every question. Some questions are stable common knowledge, while others depend on recent, changing, or private information. This project evaluates a simple adaptive routing strategy that chooses between direct answering and Wikipedia retrieval.

## Relation to RetrievalQA / TA-ARE

The adaptive pipeline uses a TA-ARE-style prompt to ask whether external retrieval is necessary. This is a lightweight approximation of the retrieval decision behavior studied in RetrievalQA-like adaptive RAG settings.

## Setup
 
Install dependencies:

```bash
pip install -r requirements.txt
```

Set your Groq API key:

```bash
export GROQ_API_KEY="your_key_here"
export TAVILY_API_KEY="your_key_here"
```

Run the full evaluation:

```bash
python main.py
```

Run a single question:

```bash
python main.py --question "What is the capital of the United States?"
```

## Baselines

- No Retrieval: answers directly from the model.
- Always Retrieval: always retrieves a Tavily web search context first.
- Adaptive Retrieval: first predicts whether retrieval is needed, then chooses the route.

## Metrics

- Retrieval decision accuracy: whether the adaptive pipeline predicted `Yes` or `No` correctly against the dataset label.
- Answer match accuracy: a simple substring-based match between the gold answer and the predicted answer.

## Dataset Notes

The dataset includes stable questions and fast-changing questions. For fast-changing items, the exact answer may change over time, so retrieval-decision accuracy is the main metric to inspect.

## Limitations

- Tavily retrieval is intentionally simple and may fail.
- Make sure `TAVILY_API_KEY` is set before running retrieval-backed tests.
- Fast-changing answers may become outdated.
- This is a mini course implementation, not a full reproduction of the paper.
