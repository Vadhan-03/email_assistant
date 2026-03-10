import streamlit as st

from email_processor import (
    classify_issue,
    summarize_email,
    generate_reply,
    check_model_available,
    DEFAULT_MODEL,
    ISSUE_CATEGORIES,
)

st.set_page_config(
    page_title="Customer Support Email Assistant",
    layout="wide",
)

st.title("Customer Support Email Assistant")

EXAMPLE_EMAIL = """Subject: Shipment delayed – Tracking ID SHP458921

Hi Team,
The shipment with tracking ID SHP458921 was supposed to arrive yesterday but the status still shows "In Transit".
This shipment is required urgently for store replenishment.
Could you please provide an updated delivery timeline?

Regards,
Arun Mehta"""

if "email_ta" not in st.session_state:
    st.session_state["email_ta"] = ""

if st.button("Load example email"):
    st.session_state["email_ta"] = EXAMPLE_EMAIL
    st.rerun()

email_text = st.text_area(
    "Paste customer email",
    height=220,
    placeholder="Paste the full email including subject and body...",
    key="email_ta",
)

col1, col2 = st.columns([1, 4])
with col1:
    analyze = st.button("Analyze Email", type="primary")
with col2:
    pass

if analyze:
    if not email_text.strip():
        st.warning("Please paste an email first.")
    else:
        m = DEFAULT_MODEL
        with st.spinner("Analyzing..."):
            try:
                issue = classify_issue(email_text, model=m)
                summary = summarize_email(email_text, model=m)
                reply = generate_reply(email_text, issue_type=issue, model=m)
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
                st.info("Ensure you have a stable internet connection for the first run to download the model, and that 'transformers' and 'torch' are installed.")
            else:
                st.success("Done.")
                st.markdown("### Issue Type")
                st.info(issue)
                st.markdown("### Email Summary")
                st.info(summary)
                st.markdown("### Suggested Reply")
                st.text_area("Reply (copy as needed)", value=reply, height=200, label_visibility="collapsed")

                st.markdown("---")
                st.markdown("**Combined output**")
                st.code(
                    f"""Issue Type:
{issue}

Summary:
{summary}

Reply:
{reply}""",
                    language=None,
                )