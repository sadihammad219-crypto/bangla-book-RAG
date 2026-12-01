import streamlit as st

from rag_pipeline import answer_question


st.set_page_config(
    page_title="ইন্দিরা | Bangla Book AI",
    page_icon="📚",
    layout="centered"
)

st.title("📚 ইন্দিরা — AI Book Assistant")

st.caption(
    "বঙ্কিমচন্দ্র চট্টোপাধ্যায়ের উপন্যাস "
    "ইন্দিরার ওপর ভিত্তি করে তৈরি RAG Chatbot"
)

st.info(
    "এই AI Assistant শুধুমাত্র নির্বাচিত বইয়ের "
    "তথ্যের ভিত্তিতে উত্তর দেওয়ার চেষ্টা করে।"
)


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📖 উৎস ও অধ্যায় দেখুন"):

                for source in message["sources"]:

                    st.markdown(
                        f"**Source [{source['source_id']}]**"
                    )

                    st.write("Chapter:", source["chapter"])
                    st.write("Chunk:", source["chunk_id"])

                    st.write(
                        "Similarity:",
                        round(source["similarity_score"], 4)
                    )

                    if source["source_url"]:
                        st.markdown(
                            f"[মূল অধ্যায় দেখুন]({source['source_url']})"
                        )

                    st.write(source["text"])

                    st.divider()


# User input
question = st.chat_input("ইন্দিরা বই সম্পর্কে প্রশ্ন করো...")


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("বইয়ের মধ্যে প্রাসঙ্গিক তথ্য খুঁজছি..."):

            try:

                result = answer_question(question)

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                with st.expander("📖 উৎস ও অধ্যায় দেখুন"):

                    for source in sources:

                        st.markdown(
                            f"**Source [{source['source_id']}]**"
                        )

                        st.write("Chapter:", source["chapter"])
                        st.write("Chunk:", source["chunk_id"])

                        st.write(
                            "Similarity:",
                            round(source["similarity_score"], 4)
                        )

                        if source["source_url"]:
                            st.markdown(
                                f"[মূল অধ্যায় দেখুন]({source['source_url']})"
                            )

                        st.write(source["text"])
                        st.divider()

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"Error: {e}")