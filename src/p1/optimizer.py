from __future__ import annotations

import math

import numpy as np


def _validate_positive(value: float, name: str) -> float:
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a positive finite value.")
    return scalar


def almgren_chriss_trajectory(
    target_shares: float,
    adv: float,
    sigma_daily: float,
    volatility_scale: float = 1.0,
    temp_impact_coef: float = 1.0,
    perm_impact_coef: float = 0.1,
    risk_aversion: float = 1e-6,
    horizon_days: int = 10,
    n_slices: int = 20,
) -> np.ndarray:
    """Return the optimal Almgren-Chriss trade list for one order."""
    del perm_impact_coef

    adv_value = _validate_positive(adv, "adv")
    _validate_positive(temp_impact_coef, "temp_impact_coef")
    _validate_positive(horizon_days, "horizon_days")
    if n_slices <= 0:
        raise ValueError("n_slices must be positive.")
    if risk_aversion < 0.0:
        raise ValueError("risk_aversion must be non-negative.")

    total_target = float(target_shares)
    if total_target == 0.0:
        return np.zeros(n_slices, dtype=float)

    sigma = abs(float(sigma_daily)) * max(float(volatility_scale), 0.0)
    eta = max(float(temp_impact_coef) / adv_value, 1e-12)
    horizon = float(horizon_days)
    trade_sign = 1.0 if total_target > 0.0 else -1.0
    inventory = abs(total_target)
    times = np.linspace(0.0, horizon, n_slices + 1, dtype=float)

    if sigma == 0.0 or risk_aversion == 0.0:
        remaining = inventory * (1.0 - times / horizon)
    else:
        kappa = math.sqrt(risk_aversion * sigma**2 / eta)
        if kappa < 1e-12:
            remaining = inventory * (1.0 - times / horizon)
        else:
            denominator = math.sinh(kappa * horizon)
            remaining = inventory * np.sinh(kappa * (horizon - times)) / denominator

    remaining[-1] = 0.0
    trades = remaining[:-1] - remaining[1:]
    return (trade_sign * trades).astype(float, copy=False)


def cost_decomposition(
    trajectory: np.ndarray,
    adv: float,
    sigma_daily: float,
    volatility_scale: float = 1.0,
    temp_impact_coef: float = 1.0,
    perm_impact_coef: float = 0.1,
    risk_aversion: float = 1e-6,
    horizon_days: int = 10,
) -> tuple[float, float, float]:
    """Return expected market-impact, volatility, and total execution cost."""
    adv_value = _validate_positive(adv, "adv")
    _validate_positive(temp_impact_coef, "temp_impact_coef")
    _validate_positive(horizon_days, "horizon_days")
    if risk_aversion < 0.0:
        raise ValueError("risk_aversion must be non-negative.")

    trades = np.asarray(trajectory, dtype=float)
    if trades.ndim != 1:
        raise ValueError("trajectory must be one-dimensional.")
    if trades.size == 0 or np.allclose(trades, 0.0):
        return 0.0, 0.0, 0.0

    eta = max(float(temp_impact_coef) / adv_value, 1e-12)
    gamma = max(float(perm_impact_coef) / adv_value, 0.0)
    sigma = abs(float(sigma_daily)) * max(float(volatility_scale), 0.0)
    total_target = float(abs(trades.sum()))
    dt = float(horizon_days) / trades.size

    executed = np.cumsum(np.abs(trades))
    remaining_inventory = np.maximum(total_target - executed, 0.0)
    pre_trade_inventory = np.concatenate(([total_target], remaining_inventory[:-1]))

    market_impact_cost = 0.5 * gamma * total_target**2 + (eta / dt) * float(np.square(trades).sum())
    volatility_cost = risk_aversion * sigma**2 * dt * float(np.square(pre_trade_inventory).sum())
    total_cost = market_impact_cost + volatility_cost
    return float(market_impact_cost), float(volatility_cost), float(total_cost)
