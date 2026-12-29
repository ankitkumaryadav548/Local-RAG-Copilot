
from pathlib import Path
from typing import Literal

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

from app.rag.state import AgentState, RouteDecision
from app.rag.vectorstore import get_retriever


_llm = None


# Connect to the locally running Ollama model
def llm():
    global _llm

    if _llm is None:
        _llm = ChatOllama(
            model="phi3:mini",
            temperature=0,
            base_url="http://localhost:11434"
        )

    return _llm


# Add messages to the workflow trace
def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]


# Step 1: Decide whether the question needs company knowledge

# Step 1: Decide whether the question needs company knowledge
def route_question(state: AgentState):

    question = state["question"].lower()

    # Common company IT support keywords
    kb_keywords = [
        "vpn",
        "password",
        "reset",
        "mfa",
        "multi-factor",
        "authentication",
        "laptop",
        "stolen",
        "lost",
        "missing device",
        "software installation",
        "software portal",
        "company policy",
        "security",
        "firewall",
        "email",
        "it support",
        "service desk",
        "company device",
        "company computer",
        "hardware",
        "troubleshooting"
    ]

    # First check: Detect common IT support questions
    if any(keyword in question for keyword in kb_keywords):

        decision_route = "kb"

    else:

        # Second check: Use Phi-3 for other questions
        router = llm().with_structured_output(
            RouteDecision,
            method="json_schema"
        )

        decision = router.invoke(f"""
You are an enterprise IT support question router.

Choose kb for questions requiring company IT knowledge,
company procedures, policies, or technical support.

Choose direct ONLY for greetings, thanks,
and casual conversation that does not require company knowledge.

Question: {state['question']}

Return the correct route.
""")

        decision_route = decision.route

    return {
        "source_used": decision_route,
        "trace": add_trace(
            state,
            f"Router -> {decision_route.upper()}"
        )
    }

# Decide the next step after routing
def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:

    if state["source_used"] == "kb":
        return "retrieve_kb"

    return "direct_answer"


# Step 2: Retrieve relevant documents from local ChromaDB
def retrieve_kb(state: AgentState):

    docs = get_retriever().invoke(state["current_query"])

    return {
        "kb_docs": docs,
        "trace": add_trace(
            state,
            f"Local KB retrieval -> {len(docs)} chunks"
        )
    }


# Decide whether retrieved documents are available
def after_retrieve(state: AgentState) -> Literal["generate_from_kb", "insufficient"]:

    if state["kb_docs"]:
        return "generate_from_kb"

    return "insufficient"



# Step 3: Generate answer using local LLM and company documents
def generate_from_kb(state: AgentState):

    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in state["kb_docs"]
    )

    prompt = f"""
You are an enterprise IT support assistant.

Your task is to answer ONLY the user's current question.

STRICT INSTRUCTIONS:
1. Answer only the question written under USER QUESTION.
2. Use only the supplied COMPANY KNOWLEDGE BASE.
3. Do not answer other questions or discuss unrelated topics.
4. Do not create additional questions.
5. Do not repeat the company knowledge base.
6. Do not invent information.
7. Give a short, clear, numbered answer when appropriate.
8. If information is missing, clearly say so.

USER QUESTION:
{state['question']}

COMPANY KNOWLEDGE BASE:
{context}

FINAL ANSWER:
"""

    answer = llm().invoke(prompt).content.strip()

    citations = []
    seen = set()

    for doc in state["kb_docs"]:
        source = doc.metadata.get("source", "Private KB")

        if source not in seen:
            seen.add(source)

            citations.append({
                "title": Path(source).name,
                "url": "",
                "type": "private_kb"
            })

    return {
        "answer": answer,
        "source_used": "private_kb",
        "citations": citations,
        "trace": add_trace(
            state,
            "Answer generation -> PRIVATE KB using Ollama"
        )
    }



# Step 4: Handle greetings and general conversation
def direct_answer(state: AgentState):

    question = state["question"].lower()

    # Detect questions requiring live or real-time information
    live_keywords = [
        "today",
        "currently",
        "right now",
        "latest",
        "live",
        "at the moment",
        "this week"
    ]

    live_topics = [
        "weather",
        "news",
        "stock price",
        "share price",
        "traffic",
        "current temperature",
        "sports score"
    ]

    needs_live_data = (
        any(word in question for word in live_keywords)
        and any(topic in question for topic in live_topics)
    )

    if needs_live_data:
        answer = (
            "I don't have access to live or real-time information. "
            "Please check a reliable live information source "
            "for the latest updates."
        )

        trace_message = "Direct response -> Live information unavailable"

    else:
        answer = llm().invoke(f"""
You are a helpful AI assistant.

Respond naturally and briefly to the user's message.

Instructions:
- Do not invent facts.
- If you are uncertain, clearly mention it.
- Never pretend to have access to live information.
- Do not claim that you checked external websites or databases.

User message:
{state['question']}
""").content.strip()

        trace_message = "Direct response -> Ollama"

    return {
        "answer": answer,
        "source_used": "direct",
        "trace": add_trace(
            state,
            trace_message
        )
    }

# Step 5: Respond when no documents are retrieved
def insufficient(state: AgentState):

    return {
        "answer": (
            "I couldn't find enough information in the "
            "company knowledge base. "
            "Please contact the IT help desk or provide more details."
        ),
        "source_used": "insufficient_evidence",
        "trace": add_trace(
            state,
            "Stopped -> no documents retrieved from local KB"
        )
    }


# Build the LangGraph workflow
def build_graph():

    graph = StateGraph(AgentState)

    graph.add_node("route_question", route_question)
    graph.add_node("retrieve_kb", retrieve_kb)
    graph.add_node("generate_from_kb", generate_from_kb)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("insufficient", insufficient)

    # Starting point
    graph.add_edge(START, "route_question")

    # Route the question
    graph.add_conditional_edges(
        "route_question",
        route_after_router,
        {
            "retrieve_kb": "retrieve_kb",
            "direct_answer": "direct_answer"
        }
    )

    # Check whether documents were retrieved
    graph.add_conditional_edges(
        "retrieve_kb",
        after_retrieve,
        {
            "generate_from_kb": "generate_from_kb",
            "insufficient": "insufficient"
        }
    )

    # End points
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)

    return graph.compile()


# Compile the agent workflow
agent_graph = build_graph()


# Main function called by the application
def ask(question: str):

    initial: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": []
    }

    return agent_graph.invoke(initial)
