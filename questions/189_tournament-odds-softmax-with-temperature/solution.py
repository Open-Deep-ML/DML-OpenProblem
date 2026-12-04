import math

def tournament_odds(power_levels: list[float], chaos: float) -> list[float]:
    scaled = [p / chaos for p in power_levels]
    m = max(scaled)
    exps = [math.exp(s - m) for s in scaled]
    total = sum(exps)
    return [round(e / total, 4) for e in exps]
