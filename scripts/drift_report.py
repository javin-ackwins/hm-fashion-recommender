"""Did customers behave differently this week? Prints a report and saves a chart.

Usage (from the repo root):
    uv run python scripts/drift_report.py
"""

from datetime import timedelta

import matplotlib

matplotlib.use("Agg")                     # draw to a file, no window needed
import matplotlib.pyplot as plt
import polars as pl

from recsys_hm.data import PROJECT_ROOT, load_articles, load_customers, load_transactions
from recsys_hm.drift import ACT, PROPERTIES, WATCH, add_properties, biggest_changes, weekly_drift

tx = load_transactions()
last_day = tx["t_dat"].max()
purchases = add_properties(tx, load_articles(), load_customers())
del tx
drift = weekly_drift(purchases)


def week_end(weeks_ago: int):
    return last_day - timedelta(days=7 * weeks_ago)


print(f"Newest week: {week_end(1) + timedelta(days=1)} to {last_day}, compared with the 4 weeks before\n")
for r in drift.filter(pl.col("weeks_ago") == 0).sort("psi", descending=True).iter_rows(named=True):
    verdict = "BIG CHANGE" if r["psi"] > ACT else "watch" if r["psi"] > WATCH else "normal"
    print(f"{r['property']:<18} PSI {r['psi']:.3f}   {verdict}")
    if r["psi"] > WATCH:
        for value, before, now in biggest_changes(purchases, PROPERTIES[r["property"]]):
            print(f"        {value:<28} {before:5.1f}% -> {now:5.1f}% of sales")

print("\nThe 8 biggest changes in two years:")
for r in drift.sort("psi", descending=True).head(8).iter_rows(named=True):
    value, before, now = biggest_changes(purchases, PROPERTIES[r["property"]], r["weeks_ago"], n=1)[0]
    print(f"   week ending {week_end(r['weeks_ago'])}   {r['property']:<18} PSI {r['psi']:.2f}   "
          f"{value}: {before:.0f}% -> {now:.0f}%")

fig, ax = plt.subplots(figsize=(14, 6))
for name in PROPERTIES:
    part = drift.filter(pl.col("property") == name).sort("weeks_ago", descending=True)
    ax.plot([week_end(w) for w in part["weeks_ago"]], part["psi"].to_list(), marker="o", ms=3, lw=1.6, label=name)
for level, text, color in [(WATCH, "watch", "orange"), (ACT, "big change", "red")]:
    ax.axhline(level, color=color, ls="--", lw=1)
    ax.text(week_end(drift["weeks_ago"].max()), level, f"{text} ({level})", color=color, va="bottom", fontsize=9)
ax.set_ylabel("PSI (0 = same as the 4 weeks before)")
ax.set_title("How much did shopping change, week by week?", fontsize=13, fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(loc="upper right")
fig.autofmt_xdate()
fig.tight_layout()
file = PROJECT_ROOT / "reports" / "drift.png"
file.parent.mkdir(exist_ok=True)
fig.savefig(file, dpi=110)
print(f"\nChart saved to {file}")