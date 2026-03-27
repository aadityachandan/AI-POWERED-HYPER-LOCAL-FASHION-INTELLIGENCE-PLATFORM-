import requests
from typing import Dict, Any

def get_weather(latitude: float, longitude: float) -> Dict[str, Any]:
    """
    Fetches real-time weather data for given coordinates using the Open-Meteo API.
    Returns temperature, relative humidity, and precipitation.
    No API key is required.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,precipitation",
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        current = data.get("current", {})
        return {
            "temperature_celsius": current.get("temperature_2m"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "latitude": latitude,
            "longitude": longitude
        }
    except requests.exceptions.RequestException as e:
        print(f"Error fetching weather data: {e}")
        # Fallback values if API fails
        return {
            "temperature_celsius": 25.0,
            "humidity_percent": 60.0,
            "precipitation_mm": 0.0,
            "latitude": latitude,
            "longitude": longitude,
            "error": str(e)
        }

# Pre-defined Indian City Coordinates
INDIAN_CITIES = {
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "bengaluru": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "chennai": (13.0827, 80.2707)
}

if __name__ == "__main__":
    print("Testing Open-Meteo API for Mumbai...")
    weather = get_weather(*INDIAN_CITIES["mumbai"])
    print(weather)
