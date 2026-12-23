"""Human-facing review of a draft. No source data or customer IDs in the output."""
from .interpretations import ANCHOR, COHORT, LABEL, WINDOW, UNIT

CHOICES = {
    "first_observed_order": "при первом заказе", "each_order": "при каждом заказе",
    "new_customers": "новые клиенты", "all_customers": "все клиенты",
    "returning_customers": "ранее наблюдавшиеся клиенты",
    "customer": "один прогноз на клиента", "order": "один прогноз на заказ",
    "next_order_within_horizon": "есть следующий заказ",
    "no_order_within_horizon": "нет следующего заказа",
    True: "включительно", False: "исключая последний день",
}
HEADERS = {ANCHOR: "Прогноз", COHORT: "Валидация", LABEL: "Положительная метка",
           WINDOW: "Граница окна", UNIT: "Единица наблюдения"}


def markdown(result):
    lines = ["# Разбор постановки задачи", ""]
    if "error" in result:
        return "Ошибка проверки — " + result["error"]
    info = result.get("interpretations", {})
    if info:
        lines += [f"Возможных трактовок в модели заказов — **{info['count']}**.", ""]
        if info.get("forced"):
            lines.append("## Что следует из заданных условий")
            lines.append("")
            for k,v in info["forced"].items():
                lines.append(f"- {HEADERS[k]} — {CHOICES[v]}.")
            lines.append("")
    if result.get("contrast"):
        varying = list(info["questions"])
        headers = [HEADERS[k] for k in varying] + ["Обучение", "Валидационная выборка"]
        lines.extend(["## Как меняется разметка", "",
                      "В ячейках указано число положительных меток из общего числа примеров.", "",
                      "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        for row in result["contrast"]:
            cells = [CHOICES[row["choice"][k]] for k in varying]
            cells.extend(f"{row[p]['positive']} из {row[p]['examples']}" for p in ("train","validation"))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    for layer, title in (("problem","Постановка задачи"), ("execution","Настройки поиска"),
                         ("capabilities","Ограничения исполнителя")):
        if result["unresolved"][layer]:
            lines.extend(["## " + title,""])
            for issue in result["issues"]:
                k = issue["path"]
                if k in result["unresolved"][layer]:
                    choice = info.get("options",{}).get(k, [])
                    options = " / ".join(CHOICES[v] for v in choice)
                    suffix = f" {options[0].upper()}{options[1:]}." if options else ""
                    lines.append(f"- {issue['message']}{suffix} (`{k}`)")
            lines.append("")
    if not result["issues"]:
        lines.append("Статическая проверка пройдена.")
    return "\n".join(lines).rstrip()
