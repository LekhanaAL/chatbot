# India Travel Chatbot

## Overview

The India Travel Chatbot is a simple Flask-based backend application designed to provide travel recommendations for popular destinations in India. It utilizes a basic chatbot logic to process user inputs and generate responses based on predefined keywords related to Indian travel destinations.

## Features

- Responds to user queries about travel destinations in India.
- Provides brief descriptions of popular Indian destinations such as the Taj Mahal, Goa, Kerala, and the Himalayas.
- Offers a generic response for queries outside the predefined keywords.

## Getting Started

Follow these instructions to set up and deploy the India Travel Chatbot:

### Prerequisites

- Python 3.x installed on your system.
- Basic understanding of Flask web framework.

### Installation

1. Clone the repository to your local machine:

   ```
   git clone <repository-url>
   ```

2. Navigate to the project directory:

   ```
   cd india-travel-chatbot
   ```

3. Install Flask using pip:

   ```
   pip install Flask
   ```

### Usage

1. Run the Flask application:

   ```
   python app.py
   ```

2. The Flask server will start running locally. By default, it listens on port 5000.

3. Send POST requests to `http://localhost:5000/chat` with JSON payload containing user input:

   ```json
   {
       "user_input": "Tell me about Goa."
   }
   ```

4. The server will respond with JSON containing the chatbot's response:

   ```json
   {
       "response": "Goa is known for its beautiful beaches, vibrant nightlife, and Portuguese heritage. It's a popular destination for beach lovers and party-goers."
   }
   ```

### Deployment

To deploy the India Travel Chatbot to a public server, follow these steps:

1. Choose a hosting platform such as Heroku, PythonAnywhere, or AWS.
2. Deploy your Flask application to the chosen platform according to its deployment instructions.
3. Configure your chatbot service (e.g., Geminie.ai) to send user inputs to the deployed endpoint.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
