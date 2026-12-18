from langchain_ollama import ChatOllama

model = ChatOllama(model = "llama3.2:latest")
response = model.invoke("Who are you? explain in a sentence!")
print(response.content)