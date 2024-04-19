from chatbot import Chatbot

def main():
    # Load and preprocess the dataset
    data = load_and_preprocess_data()
    # Initialize the chatbot with preprocessed data
    chatbot = Chatbot(data)
    print("Welcome to the Travel Chatbot!")
    while True:
        user_input = input("You: ")
        response = chatbot.respond(user_input)
        print("Chatbot:", response)

if __name__ == "__main__":
    main()
