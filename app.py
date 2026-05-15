from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from rag.config import load_settings

if "settings" not in st.session_state:
    st.session_state.settings = load_settings()

pg = st.navigation([
    st.Page("pages/chat.py", title="Chat", icon="💬", default=True),
    st.Page("pages/settings.py", title="Settings", icon="⚙️"),
])
pg.run()
