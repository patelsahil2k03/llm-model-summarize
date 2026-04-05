'''
requirements.txt file contents:

langchain==0.0.154
PyPDF2==3.0.1
python-dotenv==1.0.0
streamlit==1.18.1
faiss-cpu==1.7.4
streamlit-extras
'''


# def llm_init(file_path: str):
#     '''
#     file_path str : The file path for the model
#     '''
#
#     llm = LlamaCpp(
#         model_path=f'{file_path}',
#         temperature=0.7,
#         max_tokens=1000,
#         top_p=1,
#         callback_manager=callback_manager,
#         verbose=True,  # Verbose is required to pass to the callback manager
#     )
#     return llm

# import faulthandler
# faulthandler.enable()
# from langchain.llms import LlamaCpp
# from langchain.prompts import PromptTemplate
# from langchain.chains import LLMChain
# from langchain.callbacks.manager import CallbackManager
# from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
# from langchain.callbacks.stdout import StdOutCallbackHandler
# from langchain.schema import HumanMessage,SystemMessage,AIMessage

import streamlit as st
from dotenv import load_dotenv
import pickle
from PyPDF2 import PdfReader
from streamlit_extras.add_vertical_space import add_vertical_space
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import LlamaCpp  # Change this import to use your own LLM model
from langchain.chains.question_answering import load_qa_chain
from langchain.callbacks import get_openai_callback
import os
import zipfile
from langchain.llms import LlamaCpp


# Sidebar contents
with st.sidebar:
    st.title('🤗💬 LLM Chat App')
    st.markdown('''
    ## About
    This app is an LLM-powered chatbot built using:
    - [Streamlit](https://streamlit.io/)
    - [LangChain](https://python.langchain.com/)
    - Your own LangChain LLM model

    ''')
    add_vertical_space(5)
    st.write('Made with ❤️ by [Semantic_Sheriffs]')

load_dotenv()



def llm_init():
    # Initialize your own LangChain LLM model here
    # llm = LlamaCpp(
    #     model_path=file_path,

    # Testing model using hugging face api
    # Embedding model from HuggingFace. Currently only hugging face model is supported.

    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))

    from langchain.embeddings import HuggingFaceBgeEmbeddings
    from langchain.llms.huggingface_pipeline import HuggingFacePipeline
    import faulthandler
    faulthandler.enable()

    def embedding_model_init(model_name: str,
                             model_kwargs: dict,
                             encode_kwargs: dict,
                             cache_folder: str
                             ):
        embedding_func = HuggingFacePipeline.from_model_id(
            model_id='mrm8488/t5-base-finetuned-summarize-news',
            task='summarization',
            # model_kwargs=model_kwargs,
            pipeline_kwargs=encode_kwargs,
        )
        return embedding_func

    model_name = "mrm8488/t5-base-finetuned-summarize-news",
    # model_kwargs = {'device': 'cpu'},
    encode_kwargs = {'normalize_embeddings': True, },
    # cache_folder='.\\hugging_face_model\\'
    cache_folder = '.\\model\\'

    func = embedding_model_init(model_name=model_name, model_kwargs=None, encode_kwargs=None, cache_folder=cache_folder)
    response = func._call(
        prompt='India suspends visas for Canadians as row escalatesIndia has suspended visa services for Canadian citizens amid an escalating row over the killing of a Sikh separatist on Canadian soil Visa service provider BLS posted a message from Indias mission blaming operational reasons for the decision Tensions flared this week after Canada said it was investigating credible allegations linking India with the murder of the separatist leader India angrily rejected the allegation calling it absurd Analysts say relations between the countries which have been strained for months are now at an alltime low The message about the suspension of visas was first posted on the BLS website on Thursday Important notice from Indian Mission Due to operational reasons with effect from 21 September 2023 Indian visa services have been suspended till further notice it read Indias foreign ministry refused to comment on the matter and asked the BBC to refer to the BLS website The move comes a day after India issued an advisory urging its citizens travelling to or living in Canada to exercise utmost caution in view of the growing antiIndia activities and politicallycondoned hate crimes and criminal violence in Canada India sends the highest number of international students to Canada  in 2022 they made up 40 of total overseas students at 320000')
    print("Response = ", response)



    # llm = LlamaCpp(
    #     model_path="D:\\SAHIL work in SEM 7\\SIH Hackathon\\mistral-7b-v0.1.Q4_K_M.gguf",
    #     model_format="gguf",
    #     temperature=0.7,
    #     max_tokens=1000,
    #     top_p=1,
    #     callback_manager=None,
    #     verbose=True,  # Verbose is required to pass to the callback manager
    # )
    # return llm

# def load_llm():
#     llm = CTransformers(
#         model = 'E:/LLMS/mistral-7b-instruct-v0.1.Q8_0.gguf',
#         model_type = "mistral",
#         max_new_tokens = 512,
#         temperature = 0.5
#     )
#     return llm



def main():
    st.header("Chat with PDF 💬")

    # Upload your own LLM model (assuming it's provided as a ZIP file)
    llm_model = st.file_uploader("Upload your LangChain LLM model", type=['zip'])

    # Allow users to upload the PDF file
    pdf = st.file_uploader("Upload your PDF", type=['pdf'])

    if llm_model:
        # Extract and load your own LangChain LLM model
        with zipfile.ZipFile(llm_model, 'r') as zip_ref:
            zip_ref.extractall('llm_model_directory')
        llm_model_directory = 'llm_model_directory'
        llm = llm_init(llm_model_directory)  # Initialize your LangChain LLM model

    if pdf is not None:
        pdf_reader = PdfReader(pdf)

        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_text(text=text)

        # # embeddings
        store_name = pdf.name[:-4]
        st.write(f'{store_name}')
        # st.write(chunks)

        if os.path.exists(f"{store_name}.pkl"):
            with open(f"{store_name}.pkl", "rb") as f:
                VectorStore = pickle.load(f)
        else:
            embeddings = OpenAIEmbeddings()
            VectorStore = FAISS.from_texts(chunks, embedding=embeddings)
            with open(f"{store_name}.pkl", "wb") as f:
                pickle.dump(VectorStore, f)

        # Accept user questions/query
        query = st.text_input("Ask questions about your PDF or LangChain LLM model:")

        if query:
            if "LangChain LLM" in query:
                # Handle queries related to the LangChain LLM model using 'llm'
                response = llm.answer(query)
            else:
                docs = VectorStore.similarity_search(query=query, k=3)

                # Use your LLM model for question answering
                chain = load_qa_chain(llm=llm, chain_type="stuff")
                with get_openai_callback() as cb:
                    response = chain.run(input_documents=docs, question=query)
                    print(cb)
            st.write(response)

if __name__ == '__main__':
    llm = llm_init()
    print(llm)

# if __name__ == '__main__':
#     main()
