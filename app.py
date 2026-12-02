import streamlit as st
import os
from htmlTemplates import css, bot_template, user_template
from rag.ingestion import load_law_book_data
#faiss runs locally. we can store in our own machine instead of cloud

def handle_userinput(user_question) :
    response = st.session_state.conversation({"question": user_question})
    st.session_state.chat_history = response['chat_history']

    # for i, message in enumerate(st.session_state.chat_history):
    #     if i % 2 == 0:
    #         st.write(user_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
    #     else:
    #         st.write(bot_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
    

def main() :

    import os
    # from dotenv import load_dotenv
    # load_dotenv()
    # print("DEBUG - API Key:", os.getenv("OPENAI_API_KEY"))
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
    st.set_page_config(page_title="Chat with Indian Law", page_icon="⚖️")

    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state :
        with st.spinner("Loading Indian Law Book..."):
            st.session_state.conversation = load_law_book_data()
    if "chat_history" not in st.session_state :
        st.session_state.chat_history = []

    st.header("Chat with Indian Law ⚖️ ")

    with st.form(key="qa form", clear_on_submit=True):
        user_question = st.text_input("Ask a question about Indian Law:", key="user_input")
        submitted = st.form_submit_button("Ask")

    if submitted and user_question:
        handle_userinput(user_question)

    if st.session_state.chat_history:
        for message in reversed(st.session_state.chat_history):
            if message.type == "human":
                st.write(user_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
            else:
                st.write(bot_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
    
    # user_question = st.text_input("Ask a question about Indian Law:", key="user_input")
    # if user_question:
    #     handle_userinput(user_question)
    #     user_question = ""

    

    
if __name__ == '__main__':
    main()