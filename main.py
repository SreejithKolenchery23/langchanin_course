from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
import os

def main():
    load_dotenv()

    information ="""
    The name Sreejith Kolenchery is associated with several individuals, primarily in the fields of software development and medicine. Kolenchery is also a town in the Ernakulam district of Kerala, India, and the name may indicate a geographic connection
    """
    summary_prompt = """
    Summarize the following information about {information}:
    
    """
    summary_prompt_template = PromptTemplate(template=summary_prompt, input_variables=["information"])
  

    #llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm = ChatOllama(model="gemma3:270m")
    chain = summary_prompt_template | llm
    summary1 = chain.invoke({"information": information})
    print(summary1.content)

if __name__ == "__main__":
    main()
