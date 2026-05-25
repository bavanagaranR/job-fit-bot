from dotenv import load_dotenv
import os
from groq import Groq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)

# conversation history - starts with system prompt
messages = [
    {
        "role": "system",
        "content": "You are an expert AI engineer. Answer only about AI, LLMs, and software development. Keep answers short and clear."
    }
]

print("AI Chatbot Ready! Type 'quit' to exit")
print("-" * 40)

# Loop forever until user types quit
while True:

    # Get user input
    user_input = input("You: ")

    # If user types quit - stop the program
    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    # Add user message to history
    messages.append({
        "role": "user",
        "content": user_input
    })

    # Send to AI
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.7,
        messages=messages
    )

    # Get answer
    answer = response.choices[0].message.content

    # Add AI answer to history too
    messages.append({
        "role": "assistant",
        "content": answer
    })

    # Print AI answer
    print(f"AI: {answer}")
    print("-" * 40)