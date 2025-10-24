import json
import re
from langchain.document_loaders import UnstructuredFileLoader
from langchain.schema.runnable import RunnableLambda
from langchain.text_splitter import CharacterTextSplitter
from langchain.retrievers import WikipediaRetriever
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
import streamlit as st

st.set_page_config(
    page_title="Chunbae's QuizGPT",
    page_icon="🍔",
)


# Functions
def is_valid_openai_key(key):
    return bool(re.match(r"^sk-[\S]{10,}$", key))  # Start with 'sk-'


@st.cache_data(show_spinner="Loading file...")
def split_file(file):
    file_content = file.read()
    file_path = f"./.cache/quiz_files/{file.name}"
    with open(file_path, "wb") as f:
        f.write(file_content)
    splitter = CharacterTextSplitter.from_tiktoken_encoder(
        separator="\n",
        chunk_size=600,
        chunk_overlap=100,
    )
    loader = UnstructuredFileLoader(file_path)
    docs = loader.load_and_split(text_splitter=splitter)
    return docs


@st.cache_data(show_spinner="Searching wikipedia...")
def wiki_search(term):
    retriever = WikipediaRetriever(top_k_results=5)
    docs = retriever.get_relevant_documents(topic)
    return docs


# Sidebar
with st.sidebar:
    openai_api_key = st.text_input("OpenAI API Key")

    hardcore = st.toggle(
        "Hardcore 💀", help="If you turn on this option, you’re in for a taste of hell!"
    )

    topic = None
    docs = None
    choice = st.selectbox(
        "Choose what you want to use",
        (
            "File",
            "Wikipedia Article",
        ),
    )
    if choice == "File":
        file = st.file_uploader(
            "Upload a txt, pdf or docx file",
            ["pdf", "txt", "docx"],
        )
        if file:
            docs = split_file(file)
    else:
        topic = st.text_input("Name of the article")
        if topic:
            docs = wiki_search(topic)

    st.markdown(
        "[🍔 Chunbae's Repo](https://github.com/chunbae-like-talisker/quiz-gpt)"
    )


# Prompt
def format_docs(docs):
    return "\n\n".join(document.page_content for document in docs)


questions_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
    You are a helpuful assistant that is role playing as a teacher.

    Based ONLY on the following context make 7 questions to test the user's
    knowledge about the next.

    Each question should have 4 answers, three of them must be incoreect and
    one should be correct.

    After generating the multiple choice question and answer,
    create a helpful **hint** that can guide a user toward the correct answer if they get it wrong.
    Guidelines:
    - The user can’t refer to the context, so you’ll need to create hints based on general knowledge.
    - The hint should promote close reading or logical elimination of wrong answers.
    - Keep it short and focused—1 to 2 sentences is ideal.

    {level}

    Your turn!

    Context: {context}
    """,
        )
    ]
)


@st.cache_data(show_spinner="Making quiz...")
def run_quiz_chain(_docs, is_hard, topic):
    easy_prompt = """
    Make a **very easy multiple choice question** that can be answered even by someone who only skimmed the text.
    Guidelines:
    - Avoid confusing numbers, dates, or statistics.
    - Use simple, clear facts stated explicitly in the text.
    - Ensure the 4 answer choices are **completely different in meaning** (e.g., cat, airplane, democracy, sandwich) so the correct answer is obvious.
    - The question should test basic reading comprehension, not critical thinking.
    - The goal is to make the correct answer stand out clearly for anyone with minimal attention.
    """

    hard_prompt = """
    Make a **difficult multiple choice question** that requires close and careful reading to answer correctly.
    Guidelines:
    - Focus on confusing or easy-to-misremember information such as:
    - Numbers (years, quantities, statistics)
    - Comparisons (e.g., larger/smaller, before/after)
    - Subtle factual distinctions
    - Ensure all 4 answer choices are **very similar** in wording and meaning, so only someone who has carefully read the context can pick the right one.
    - Avoid using obviously wrong or silly distractors—each option should appear plausible at a glance.
    - The question should test detailed memory and close reading, not just general understanding.
    """

    questions_chain = (
        {
            "context": format_docs,
            "level": RunnableLambda(
                lambda x: hard_prompt if is_hard else easy_prompt,
            ),
        }
        | questions_prompt
        | llm
    )

    return questions_chain.invoke(_docs)


function = {
    "name": "create_quiz",
    "description": "function that takes a list of questions and answers and returns a quiz",
    "parameters": {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                        },
                        "answers": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "answer": {
                                        "type": "string",
                                    },
                                    "correct": {
                                        "type": "boolean",
                                    },
                                },
                                "required": ["answer", "correct"],
                            },
                        },
                        "hint": {
                            "type": "string",
                        },
                    },
                    "required": ["question", "answers"],
                },
            }
        },
        "required": ["questions"],
    },
}


# Body
if not docs:
    st.markdown(
        """
    ## Welcome to Chunbae's QuizGPT!

    I will make a quiz from Wikipedia articles or files you upload to test
    your knowledge and help you study.

    Get started by uploading a file or searching on Wikipedia in the sidebar.
    """
    )
    st.stop()


if openai_api_key == "":
    st.warning("Enter OpenAI API key to get started", icon="🔥")
    st.stop()
elif not is_valid_openai_key(openai_api_key):
    st.error("Enter valid OpenAI API key to get started", icon="❌")
    st.stop()

llm = ChatOpenAI(
    model="gpt-5-nano-2025-08-07",
    temperature=1,
    openai_api_key=openai_api_key,
).bind(
    function_call={
        "name": "create_quiz",
    },
    functions=[function],
)

response = run_quiz_chain(docs, hardcore, topic if topic else file.name)
response = response.additional_kwargs["function_call"]["arguments"]
response = json.loads(response)

correct_count = 0
total_questions = len(response["questions"])

with st.form("questions_form"):
    for question in response["questions"]:
        value = st.radio(
            question["question"],
            [answer["answer"] for answer in question["answers"]],
            index=None,
        )
        if {"answer": value, "correct": True} in question["answers"]:
            st.success("Correct!")
            correct_count += 1
        elif value is not None:
            hint = question["hint"]
            st.error(f"That’s too bad! Let me give you a hint.\n\n{hint}")
    submit = st.form_submit_button()

if submit:
    if correct_count == total_questions:
        st.balloons()
        st.success("🎉 Perfect score! You're unstoppable.")
