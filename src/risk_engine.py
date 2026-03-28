def calculate_risk(model_confidence: float, rule_flags: list):
    """
    Combine ML confidence and rule-based signals
    into a final risk score (0-100) and risk level.
    """

    ml_score = model_confidence * 70
    rule_score = min(len(rule_flags) * 10, 30)

    total_score = ml_score + rule_score
    total_score = round(min(total_score, 100), 2)

    # Risk Level Classification
    if total_score >= 75:
        risk_level = "HIGH"
    elif total_score >= 40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return total_score, risk_level
