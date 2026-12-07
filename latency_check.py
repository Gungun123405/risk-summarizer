import time

import numpy as np
import requests

import api  # loads the model and spaCy once

URL = "http://127.0.0.1:8000/analyze"

ARTICLES = [
    "Shares in the bank fell 4% on Monday after the company reported a $2 billion loss and warned of tighter liquidity.",
    "The Senate voted on Tuesday to pass a bill tightening disclosure rules for political donations, sending the measure to the president, who has said he will sign it.",
    "The striker scored twice in the final ten minutes to secure a 3-2 win and send the club into the cup final for the first time in a decade.",
    "A major chipmaker unveiled a new processor on Thursday, promising faster artificial intelligence workloads, while regulators in Europe opened an inquiry into the company's data practices.",
    "The singer's new album debuted at number one on the charts this week, and her tour dates sold out within hours, according to the promoter.",
    (
        "The central bank held interest rates steady on Wednesday but signalled that cuts could come later this year "
        "if inflation continues to ease. Governor statements pointed to cooling wage growth and a softer labour market, "
        "though officials warned that energy prices remain a risk. Markets reacted calmly, with bond yields edging lower "
        "and the currency slipping against the dollar. Analysts at several banks said the decision reflects a cautious "
        "approach, noting that households with variable-rate mortgages are still under pressure. Meanwhile, retailers "
        "reported weaker spending in the latest quarter, and several large companies cut their profit forecasts, citing "
        "higher borrowing costs and uncertain demand. The finance ministry said it will publish revised growth "
        "projections next month, and economists expect the figures to show a slower recovery than previously assumed. "
        "Regulators have also asked lenders to report their exposure to commercial property, an area that has seen "
        "falling valuations and rising defaults in recent months."
    ),
]


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t0) * 1000


def stage_timings(n=18):
    rows = {"classify": [], "entities": [], "llm": []}
    for i in range(n):
        text = ARTICLES[i % len(ARTICLES)]
        (label, _), ms = timed(api.classify_article, text)
        rows["classify"].append(ms)
        _, ms = timed(api.extract_entities, text)
        rows["entities"].append(ms)
        _, ms = timed(api.summarize_article, text, label)
        rows["llm"].append(ms)
        time.sleep(2)  # stay under Groq's free-tier rate limit
    return {k: v[3:] for k, v in rows.items()}  # drop warm-up runs


def end_to_end(n=24):
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        r = requests.post(URL, json={"text": ARTICLES[i % len(ARTICLES)]}, timeout=60)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code == 200:
            times.append(ms)
        else:
            print("non-200 response:", r.status_code)
        time.sleep(2)
    return times[3:]  # drop warm-up


def report(name, values):
    print(
        f"{name:11s} n={len(values):3d}  "
        f"p50={np.percentile(values, 50):7.0f} ms  "
        f"p95={np.percentile(values, 95):7.0f} ms"
    )


if __name__ == "__main__":
    print("Per-stage timings:")
    for name, values in stage_timings().items():
        report(name, values)
    print("\nEnd to end (through the running server):")
    report("end-to-end", end_to_end())