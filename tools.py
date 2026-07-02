"""
Tool definitions for the Bedrock agent.

Each tool has two parts:
1. A JSON "spec" describing its name, purpose, and input schema
   (this is what we hand to the model so it knows the tool exists).
2. A Python function that actually executes it.

Add new tools by writing a spec + function, then registering both
in TOOL_SPECS and TOOL_FUNCTIONS at the bottom of this file.
"""

import ast
import operator
import requests


# ---------------------------------------------------------------------------
# Tool: get_weather
# ---------------------------------------------------------------------------
def get_weather(city: str) -> str:
    """Look up current weather for a city using the free Open-Meteo API
    (no API key required)."""
    try:
        # Step 1: geocode the city name to lat/lon
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()

        if not geo_data.get("results"):
            return f"Could not find a location matching '{city}'."

        place = geo_data["results"][0]
        lat, lon = place["latitude"], place["longitude"]
        resolved_name = f"{place['name']}, {place.get('country', '')}"

        # Step 2: fetch current weather for that lat/lon
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,relative_humidity_2m",
            },
            timeout=10,
        )
        weather_resp.raise_for_status()
        current = weather_resp.json()["current"]

        return (
            f"Weather in {resolved_name}: "
            f"{current['temperature_2m']}°C, "
            f"humidity {current['relative_humidity_2m']}%, "
            f"wind {current['wind_speed_10m']} km/h."
        )
    except requests.RequestException as e:
        return f"Weather lookup failed: {e}"


# ---------------------------------------------------------------------------
# Tool: calculator
# ---------------------------------------------------------------------------
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node):
    """Recursively evaluate a parsed arithmetic expression, allowing only
    numbers and the operators in _ALLOWED_OPS. This avoids using eval()
    on model-generated input."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed.")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](
            _safe_eval(node.left), _safe_eval(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression, e.g. '(12 + 8) * 3'."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return str(result)
    except Exception as e:
        return f"Could not evaluate '{expression}': {e}"


# ---------------------------------------------------------------------------
# Tool: convert_units
# ---------------------------------------------------------------------------
_CONVERSIONS = {
    ("km", "mi"): lambda v: v * 0.621371,
    ("mi", "km"): lambda v: v / 0.621371,
    ("kg", "lb"): lambda v: v * 2.20462,
    ("lb", "kg"): lambda v: v / 2.20462,
    ("c", "f"): lambda v: v * 9 / 5 + 32,
    ("f", "c"): lambda v: (v - 32) * 5 / 9,
}


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a value between common units (km/mi, kg/lb, c/f)."""
    key = (from_unit.strip().lower(), to_unit.strip().lower())
    if key not in _CONVERSIONS:
        supported = ", ".join(f"{a}->{b}" for a, b in _CONVERSIONS)
        return f"Unsupported conversion '{from_unit}->{to_unit}'. Supported: {supported}"
    result = _CONVERSIONS[key](value)
    return f"{value} {from_unit} = {round(result, 3)} {to_unit}"


# ---------------------------------------------------------------------------
# Registration: specs (given to the model) + functions (executed locally)
# ---------------------------------------------------------------------------
TOOL_SPECS = [
    {
        "toolSpec": {
            "name": "get_weather",
            "description": "Get the current weather for a given city name.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "City name, e.g. 'Hyderabad' or 'Paris'",
                        }
                    },
                    "required": ["city"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression (+, -, *, /, ^, %).",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Arithmetic expression, e.g. '(12 + 8) * 3'",
                        }
                    },
                    "required": ["expression"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "convert_units",
            "description": "Convert a numeric value between common units: km<->mi, kg<->lb, c<->f.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number", "description": "Numeric value to convert"},
                        "from_unit": {"type": "string", "description": "Source unit, e.g. 'km'"},
                        "to_unit": {"type": "string", "description": "Target unit, e.g. 'mi'"},
                    },
                    "required": ["value", "from_unit", "to_unit"],
                }
            },
        }
    },
]

TOOL_FUNCTIONS = {
    "get_weather": lambda inp: get_weather(inp["city"]),
    "calculator": lambda inp: calculator(inp["expression"]),
    "convert_units": lambda inp: convert_units(
        inp["value"], inp["from_unit"], inp["to_unit"]
    ),
}
