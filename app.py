
import streamlit as st
from agents import build_search_agent, writer_chain

# ── Config ──────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind",
    page_icon="🔬",
    layout="centered"
)

# ── Lite CSS ────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: #0e1117;
        color: #eeeeee;
    }

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
    }

    h1 {
        text-align: center;
        font-size: 2rem !important;
    }

    .subtitle {
        text-align: center;
        color: #999;
        margin-bottom: 30px;
    }

    .stButton button {
        width: 100%;
        background: #ff8c32;
        color: black;
        border: none;
        font-weight: bold;
        border-radius: 8px;
        height: 45px;
    }

    .stButton button:hover {
        background: #ff7020;
        color: black;
    }

    [data-testid="stSidebar"] {
        display: none;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State ──────────────────────────────
if "report" not in st.session_state:
    st.session_state.report = ""

if "search_result" not in st.session_state:
    st.session_state.search_result = ""


# ── Header ─────────────────────────────────────
st.title("🔬 ResearchMind")

st.markdown(
    '<p class="subtitle">AI Powered Research Assistant</p>',
    unsafe_allow_html=True
)


# ── Input ──────────────────────────────────────
with st.form("research_form"):

    topic = st.text_area(
        "Research Topic",
        placeholder="Enter your research topic...",
        height=90
    )

    submitted = st.form_submit_button(
        "⚡ Generate Research",
        use_container_width=True
    )


# ── Research Pipeline ──────────────────────────
if submitted:

    if not topic.strip():
        st.warning("Please enter a research topic.")

    else:
        st.session_state.report = ""
        st.session_state.search_result = ""

        try:
            # STEP 1: Search
            with st.spinner("🔍 Searching information..."):

                search_agent = build_search_agent()

                sr = search_agent.invoke({
                    "messages": [
                        (
                            "user",
                            f"Find concise and reliable information about: {topic}. "
                            "Return only the most important facts and relevant URLs."
                        )
                    ]
                })

                search_data = sr["messages"][-1].content

                # Limit input size to save tokens
                search_data = str(search_data)[:4500]

                st.session_state.search_result = search_data

            # STEP 2: Writer
            with st.spinner("✍️ Writing research report..."):

                report = writer_chain.invoke({
                    "topic": topic,
                    "research": search_data
                })

                st.session_state.report = str(report)

            st.success("Research completed!")

        except Exception as e:
            st.error(f"Error: {str(e)}")


# ── Output ─────────────────────────────────────
if st.session_state.report:

    st.divider()

    st.subheader("📝 Research Report")

    st.markdown(st.session_state.report)

    st.download_button(
        "⬇️ Download Report",
        data=st.session_state.report,
        file_name="research_report.md",
        mime="text/markdown",
        use_container_width=True
    )

    with st.expander("View Search Results"):
        st.write(st.session_state.search_result)


# ── Footer ─────────────────────────────────────
st.divider()

st.caption("ResearchMind • Lite Edition")
