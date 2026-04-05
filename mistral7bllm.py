from langchain.llms import HuggingFacePipeline
import faulthandler
faulthandler.enable()

#
# llm = HuggingFacePipeline.from_model_id(
#     model_id="bigscience/bloom-1b7",
#     task="text-generation",
#     model_kwargs={"temperature": 0, "max_length": 64},
# )


gpu_llm = HuggingFacePipeline.from_model_id(
    model_id="TheBloke/Mistral-7B-v0.1-GGUF",
    model_type="gguf",
    task="summarization",
    device=0,  # -1 for CPU
    model_format="gguf",
    batch_size=2,  # adjust as needed based on GPU map and model size.
    model_kwargs={"temperature": 0, "max_length": 64},
    cache_folder = "C:\\Users\\sahil\\PycharmProjects\\llmmodelsummarize\\model"
)

print("LLm model =", gpu_llm)
# prompt = ""

# # gpu_chain = prompt | gpu_llm.bind(stop=["\n\n"])

# questions = []
# for i in range(4):
#     questions.append({"question": f"What is the number {i} in french?"})

# answers = gpu_chain.batch(questions)
# for answer in answers:
#     print(answer)