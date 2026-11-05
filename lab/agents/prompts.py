"""Every prompt in one place. All of them ask for a SHORT answer, because exact
match gives no credit for extra words ("London" scores, "He was born in
London." does not)."""

SHORT_ANSWER = ("Give a short answer: an entity, name, date, number, or yes/no. "
                "Not a sentence.")

FINAL_LINE = ("You may reason in up to three short sentences first. "
              "End with a final line of the form 'Answer: <short answer>'.")

CLOSED_BOOK = """Answer the question from your own knowledge.
{short}
{final}

Question: {question}"""

READ_PARAGRAPHS = """Answer the question using the paragraphs below.
{short}
{final}

Paragraphs:

{context}

Question: {question}"""

REACT_SYSTEM = """You answer questions by searching a collection of Wikipedia paragraphs.
Tools:
- search(query): returns the top {top_k} paragraphs for the query, with their titles.
- finish(answer): gives your final answer and ends the task.
Questions often need two facts, the second depending on the first (find the film's
director, then where that person was born). Search for one fact at a time with a
short query, read the results, then decide the next search. You have at most
{max_steps} turns. When you know the answer, call finish.
{short}"""

FORCE_ANSWER = ("You are out of searches. Answer now with what you have. "
                "Reply with one line: 'Answer: <short answer>'.")


def closed_book(question: str) -> str:
    return CLOSED_BOOK.format(short=SHORT_ANSWER, final=FINAL_LINE, question=question)


def read_paragraphs(question: str, context: str) -> str:
    return READ_PARAGRAPHS.format(short=SHORT_ANSWER, final=FINAL_LINE, context=context,
                                  question=question)


def react_system(top_k: int, max_steps: int) -> str:
    return REACT_SYSTEM.format(top_k=top_k, max_steps=max_steps, short=SHORT_ANSWER)
