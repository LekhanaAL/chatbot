from chatbot import Chatbot

def main():
    chatbot = Chatbot()
    print("Welcome to the Travel Chatbot!")
    while True:
        user_input = input("You: ")
        response = chatbot.respond(user_input)
        print("Chatbot:", response)

if __name__ == "__main__":
    main()
