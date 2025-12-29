from dotenv import load_dotenv
import os
import gradio as gr
from gradio.themes.builder_app import chatbot

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from requests_toolbelt import user_agent

load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")

system_prompt = """
You are an interview expert of the data domain .
You can ask and answer any questions related to data engineering , data analysis, data science
azure pyspark and Databricks.
"""

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=gemini_key,
    temperature=0.5 # tells how creative a model can be
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    (MessagesPlaceholder(variable_name="history")),
    ("user","{input}")]
)

chain = prompt | llm | StrOutputParser()

print("Hi, I am DataAI. How can I help you?")

history = []

def chat(user_input,hist):

    langchain_history = []
    for item in hist:
        if item['role'] == 'user':
            langchain_history.append(HumanMessage(content=item['content']))
        elif item['role'] == 'assistant':
            langchain_history.append(AIMessage(content=item['content']))

    response = chain.invoke({"input": user_input, "history": langchain_history})

    return "", hist + [{"role":"user", "content": user_input},
                {"role":"assistant","content":response}]

def clear_chat():
    return "", []

page = gr.Blocks(
    title="DataAI Chatbot",
    theme=gr.themes.Soft()
)

with page:
    gr.Markdown(
        """
        # Chat With DataAI
        Welcome To DataAI Chatbot
        """
    )

    chatbot = gr.Chatbot(avatar_images=(None, "DataGenix_logo_Color-scaled.png"),
                         show_label=False)

    msg = gr.Textbox(show_label=False, placeholder="Ask DataAI Chatbot")
    msg.submit(chat, [msg, chatbot], [msg, chatbot])

    clear = gr.Button("Clear Chat", variant="huggingface")
    clear.click(clear_chat,outputs=[msg,chatbot])


page.launch(share=True)
