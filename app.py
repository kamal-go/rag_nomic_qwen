
import streamlit as st

from rag import ask_question


# 1. Page configuration
st.set_page_config(
    page_title="TechNova AI Assistant",
    page_icon="🤖",
    layout="centered"
)


# 2. Application heading
st.title("🤖 TechNova AI Assistant")

st.caption(
    "Ask questions about TechNova Solutions."
)


# 3. Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# 4. Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# 5. Chat input
question = st.chat_input(
    "Ask something about TechNova..."
)


# 6. Process user question
if question:

    # Display user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)


    # Generate chatbot response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                answer = ask_question(question)

                st.markdown(answer)

                # Save assistant response
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )


# 7. Clear conversation button
if st.sidebar.button("Clear Chat"):

    st.session_state.messages = []

    st.rerun()


# 8. Sidebar information
st.sidebar.title("About")

st.sidebar.write(
    "This chatbot uses Retrieval-Augmented Generation (RAG)."
)

st.sidebar.write(
    "Models: Qwen 2.5 1.5B + Nomic Embed Text"
)
