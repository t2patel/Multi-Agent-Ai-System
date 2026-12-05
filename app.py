import streamlit as st

from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

st.set_page_config(page_title="Multi-Agent Research", page_icon="🔎", layout="wide")

STEPS = [
    "Search agent: finding sources",
    "Reader agent: reading the best page",
    "Writer: drafting the report",
    "Critic: reviewing the report",
]


def run_step(label, container, fn):
    """Run one pipeline step inside a status box and return its output."""
    with container.status(label, expanded=False) as status:
        try:
            result = fn()
            status.update(label=f"Done: {label}", state="complete")
            return result
        except Exception as e:
            status.update(label=f"Failed: {label}", state="error", expanded=True)
            st.error(f"{type(e).__name__}: {e}")
            return None


def run_pipeline(topic: str, progress_box) -> dict | None:
    state = {}

    # Step 1: search
    def search():
        agent = build_search_agent()
        res = agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
        })
        return res["messages"][-1].content

    state["search_results"] = run_step(STEPS[0], progress_box, search)
    if state["search_results"] is None:
        return None

    # Step 2: read
    def read():
        agent = build_reader_agent()
        res = agent.invoke({
            "messages": [("user",
                f"Based on the following search result about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Result:\n{state['search_results'][:800]}"
            )]
        })
        return res["messages"][-1].content

    state["scraped_content"] = run_step(STEPS[1], progress_box, read)
    if state["scraped_content"] is None:
        return None

    # Step 3: write
    research_combined = (
        f"SEARCH RESULT :\n {state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT :\n {state['scraped_content']}"
    )
    state["report"] = run_step(
        STEPS[2], progress_box,
        lambda: writer_chain.invoke({"topic": topic, "research": research_combined}),
    )
    if state["report"] is None:
        return None

    # Step 4: critic
    state["feedback"] = run_step(
        STEPS[3], progress_box,
        lambda: critic_chain.invoke({"report": state["report"]}),
    )
    if state["feedback"] is None:
        return None

    return state


def as_text(value) -> str:
    """Chains may return a string or a message object."""
    return value if isinstance(value, str) else getattr(value, "content", str(value))


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Multi-Agent Research")
    st.write(
        "Four agents work in order: search, read, write, review. "
        "Enter a topic and you get a full report with feedback."
    )
    st.markdown("**Try a topic**")
    examples = [
        "Latest advances in agentic AI",
        "How RAG improves LLM accuracy",
        "Open-source LLMs in 2026",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["topic_input"] = ex
    if st.button("Clear results", use_container_width=True):
        st.session_state.pop("result", None)
        st.session_state.pop("topic_done", None)

# ---------------- Main ----------------
st.title("Research any topic")
st.caption("Get a sourced report, reviewed by a critic agent.")

topic = st.text_input(
    "Research topic",
    key="topic_input",
    placeholder="e.g. Impact of generative AI on healthcare",
)
run = st.button("Start research", type="primary", disabled=not topic.strip())

if run:
    st.session_state.pop("result", None)
    progress_box = st.container()
    result = run_pipeline(topic.strip(), progress_box)
    if result:
        st.session_state["result"] = result
        st.session_state["topic_done"] = topic.strip()
        st.rerun()

result = st.session_state.get("result")
if result:
    st.subheader(f"Results for: {st.session_state['topic_done']}")
    report_tab, feedback_tab, sources_tab, scraped_tab = st.tabs(
        ["Report", "Critic feedback", "Search results", "Scraped content"]
    )

    with report_tab:
        report_text = as_text(result["report"])
        st.markdown(report_text)
        st.download_button(
            "Download report (.md)",
            data=report_text,
            file_name="research_report.md",
            mime="text/markdown",
        )

    with feedback_tab:
        st.markdown(as_text(result["feedback"]))

    with sources_tab:
        st.markdown(as_text(result["search_results"]))

    with scraped_tab:
        st.markdown(as_text(result["scraped_content"]))
else:
    st.info("Enter a topic above and select Start research.")