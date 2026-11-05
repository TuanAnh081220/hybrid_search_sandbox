"""Config `agent: {type: ...}` -> Agent class."""

from lab.common.registry import Registry

AGENTS = Registry("agent", {
    "closed-book": "lab.agents.baselines:ClosedBook",
    "single-rag": "lab.agents.baselines:SingleRAG",
    "oracle": "lab.agents.baselines:Oracle",
    "react": "lab.agents.react:ReActAgent",
    "ircot": "lab.agents.ircot:IRCoTAgent",
})
