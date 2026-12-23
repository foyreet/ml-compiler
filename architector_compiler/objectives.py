"""Explicit binary decision payoffs; no counterfactual or causal inference."""
from fractions import Fraction


def binary_counts(truth, predictions, positive):
    if len(truth) != len(predictions):
        raise ValueError("different lengths of truth and predictions")
    counts = dict(tp=0, fp=0, fn=0, tn=0)
    for y, pred in zip(truth, predictions):
        hit = y == positive
        chosen = pred == positive
        counts[("t" if hit == chosen else "f") + ("p" if chosen else "n")] += 1
    return counts


def scores(truth, predictions, goals):
    """Use exact rational comparisons for tie breaking, including recall."""
    counts = binary_counts(truth, predictions, goals["positive_class"])
    values = {}
    for key in ("primary", "secondary"):
        if key not in goals:
            continue
        metric = goals[key].removeprefix("maximize_")
        if metric == "profit":
            matrix = goals["payoff"]
            values[metric] = sum(counts[k] * matrix[k] for k in counts)
        elif metric == "recall":
            total = counts["tp"] + counts["fn"]
            if not total:
                raise ValueError("recall undefined: no validation positives")
            values[metric] = Fraction(counts["tp"], total)
        elif metric == "accuracy":
            values[metric] = Fraction(counts["tp"]+counts["tn"], len(truth))
        else:
            raise ValueError("unsupported binary objective")
    return counts, values


def check_objectives(goals, version, add, required):
    metrics = [goals[k] for k in ("primary", "secondary") if k in goals]
    if len(metrics) == 2 and metrics[0] == metrics[1]:
        add("invalid", "objectives.secondary", "Цели совпадают.")
    if version == "0.1" and any(k in goals for k in ("payoff", "positive_class", "ordering")):
        add("invalid", "version", "Для расширенных целей требуется IR 0.2.")
    if "secondary" in goals:
        if version == "0.1":
            add("unsupported", "objectives.secondary", "Для двух целей требуется IR 0.2.")
        else:
            required.append("objectives.ordering")
            if "maximize_macro_f1" in metrics:
                add("unsupported", "objectives.secondary", "Две цели поддержаны для accuracy, recall и прибыли.")
    elif "ordering" in goals:
        add("invalid", "objectives.ordering", "Правило приоритета требует вторую цель.")
    if "maximize_profit" in metrics:
        required.append("objectives.profit_definition")
        if version == "0.1":
            add("unsupported", "objectives", "В IR 0.1 нет модели выплат.")
        elif "payoff" not in goals:
            add("missing", "objectives.payoff", "Можно ли оценить выплату по исходу и решению без изменения самого исхода?")
            add("unsupported", "objectives", "Без таблицы выплат нужен отдельный расчёт эффекта вмешательства.")
    elif "payoff" in goals or "profit_definition" in goals:
        add("invalid", "objectives", "Описание прибыли требует цели maximize_profit.")
    if {"maximize_profit", "maximize_recall"} & set(metrics):
        if version == "0.1":
            add("unsupported", "objectives.primary", "Для двоичных целей требуется IR 0.2.")
        else:
            required.append("objectives.positive_class")
    elif "positive_class" in goals:
        add("invalid", "objectives.positive_class", "Положительный класс используется для recall или прибыли.")
