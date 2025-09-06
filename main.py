import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

# --- Configuration ---
# Load environment variables from a .env file.
# Your .env file should contain: GOOGLE_API_KEY='your_api_key_here'
load_dotenv()

# Configure the Gemini API client
# The API key is fetched from the environment variable GOOGLE_API_KEY
try:
    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
except TypeError:
    print("Google API key not found. Please set the GOOGLE_API_KEY environment variable.")
    exit()

# --- Sample Data ---
# This is our sample historical time series data.
# It represents, for example, monthly sales figures for a product.
historical_data = [
    110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160, 165,
    120, 125, 130, 135, 140, 145, 150, 155, 160, 165, 170, 175
]

# This context will be used in the second API call to adjust the forecast.
context_string = (
    "The product is seasonal with peaks in summer. A major marketing campaign "
    "is scheduled to launch in 10 timesteps from the end of the historical data, "
    "which is expected to cause a significant, sustained 25% increase in sales. "
    "Additionally, a known supply chain disruption will occur around timestep 20, "
    "likely causing a temporary 15% dip before recovering."
)

# --- Function to call Gemini ---
def get_gemini_prediction(prompt_text, model_name="gemini-1.5-flash"):
    """
    Sends a prompt to the specified Gemini model and returns the content of the response.

    Args:
        prompt_text (str): The prompt to send to the model.
        model_name (str): The model to use for the completion.

    Returns:
        str: The content of the model's response, or None if an error occurs.
    """
    try:
        model = genai.GenerativeModel(
            model_name,
            system_instruction="You are an expert time series forecasting analyst. Your responses should be precise and only in the requested JSON format."
        )
        generation_config = genai.types.GenerationConfig(
            response_mime_type="application/json",
            temperature=0.5
        )
        response = model.generate_content(prompt_text, generation_config=generation_config)
        return response.text
    except Exception as e:
        print(f"An error occurred during the API call: {e}")
        return None

# --- Main Script Logic ---
def main():
    """
    Main function to execute the two-step forecasting process.
    """
    print("--- Starting Two-Step Time Series Forecasting ---")
    print(f"Historical Data (first 5 points): {historical_data[:5]}...")
    print("-" * 20)

    # 1. First API Call: Predict future data based only on historical trends.
    print("Step 1: Generating initial forecast based on historical data...")
    prompt1 = f"""
    Given the following historical time series data, predict the next 30 timesteps.
    The data shows a clear cyclical pattern. Extrapolate this pattern forward.
    Return your prediction as a JSON object with a single key "prediction" containing an array of 30 numbers.

    Historical Data:
    {json.dumps(historical_data)}
    """

    initial_forecast_response = get_gemini_prediction(prompt1)

    if not initial_forecast_response:
        print("Failed to get initial forecast. Exiting.")
        return

    try:
        initial_prediction = json.loads(initial_forecast_response).get("prediction")
        if not initial_prediction or len(initial_prediction) != 30:
            print("Error: Initial prediction is not in the expected format.")
            return
        print("Successfully generated initial forecast.")
        print(f"Initial Prediction (first 5 points): {initial_prediction[:5]}...")
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Error parsing the first API response: {e}")
        print(f"Received response: {initial_forecast_response}")
        return

    print("-" * 20)

    # 2. Second API Call: Adjust the prediction based on the provided context.
    print("Step 2: Adjusting forecast based on new context...")
    prompt2 = f"""
    You are a forecasting expert. You have historical data and an initial 30-timestep forecast.
    Now, you are given additional context. Your task is to reason about this context and provide a final, adjusted forecast.

    Historical Data:
    {json.dumps(historical_data)}

    Initial 30-Timestep Forecast:
    {json.dumps(initial_prediction)}

    Context for Adjustment:
    "{context_string}"

    Based on the context, please provide a final, adjusted 30-timestep forecast.
    Return your final prediction as a JSON object with a single key "adjusted_prediction" containing an array of 30 numbers.
    """

    adjusted_forecast_response = get_gemini_prediction(prompt2)

    if not adjusted_forecast_response:
        print("Failed to get adjusted forecast. Exiting.")
        return

    try:
        adjusted_prediction = json.loads(adjusted_forecast_response).get("adjusted_prediction")
        if not adjusted_prediction or len(adjusted_prediction) != 30:
            print("Error: Adjusted prediction is not in the expected format.")
            return
        print("Successfully generated adjusted forecast.")
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Error parsing the second API response: {e}")
        print(f"Received response: {adjusted_forecast_response}")
        return

    print("-" * 20)

    # --- Output the results ---
    print("--- Forecast Results ---")
    print("\nInitial Forecast (based on history only):")
    print(json.dumps(initial_prediction, indent=2))

    print("\nAdjusted Forecast (with context):")
    print(json.dumps(adjusted_prediction, indent=2))
    print("\n--- Script Finished ---")


if _name_ == "_main_":
    main()