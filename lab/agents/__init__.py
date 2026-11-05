"""Phase 2: agents that answer questions by calling lab.search as a tool and
lab.llm for the LLM. Scored on answers (exact match, F1 on HotpotQA).

    interface.py   Agent, Trace, Step
    tools.py       SearchTool: Searcher + id-to-text lookup, the agent's search
    prompts.py     every prompt string
    baselines.py   ClosedBook, SingleRAG, Oracle (one LLM call each)
    react.py       ReActAgent (the LLM decides what to search, in a loop)
    ircot.py       IRCoTAgent (our code runs the loop, each reasoning sentence is the next query)
    evaluate.py    exact match, F1, gold-paragraph recall, the scores row
    experiment.py  config -> traces -> scores (`lab agent`)
"""
