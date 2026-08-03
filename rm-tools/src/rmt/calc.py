import math

import rmath as rm


def evaluate(expression):
    ns = {
        "pi": math.pi,
        "e": math.e,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "exp": math.exp,
        "log": math.log,
        "log2": math.log2,
        "log10": math.log10,
        "sqrt": math.sqrt,
        "cbrt": lambda x: x ** (1 / 3),
        "abs": abs,
        "ceil": math.ceil,
        "floor": math.floor,
        "round": round,
        "gamma": lambda x: rm.special.gamma(x) if hasattr(rm.special, 'gamma') else math.gamma(x),
        "erf": lambda x: rm.special.erf(x) if hasattr(rm.special, 'erf') else _approx_erf(x),
    }
    try:
        result = eval(expression, {"__builtins__": {}}, ns)
    except Exception as e:
        print(f"Error: {e}")
        return

    if isinstance(result, (int, float)):
        if abs(result) < 1e-10:
            print(f"{result:.10f}")
        elif abs(result) >= 1e6 or (abs(result) < 1e-4 and result != 0.0):
            print(f"{result:.6e}")
        else:
            s = f"{result:.10f}".rstrip("0").rstrip(".")
            print(s)
    else:
        print(result)
