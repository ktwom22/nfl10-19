from flask import Flask, render_template, request, send_file
import pandas as pd
import io, re, pulp, requests
from datetime import datetime

app = Flask(__name__)

# --------------------------
# Constants
# --------------------------
URL_ROSTER_CSV = "https://docs.google.com/spreadsheets/d/e/2PACX-1vQEcvQUS_HIbxKp4SbD5HUMJvhLr7tP6yXNVHMul6Ad2PrIQZF9VKgqAmESJBp4CkjfcDxvClpBqK6M/pub?gid=931005748&single=true&output=csv"

ROSTER_REQUIREMENTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "DST": 1}
FLEX_ELIGIBLE = {"RB", "WR", "TE"}
FLEX_SLOTS = 1
SALARY_CAP = 50000
NUM_LINEUPS = 10


# --------------------------
# Helper functions
# --------------------------
def fetch_csv(url: str) -> pd.DataFrame:
    r = requests.get(url)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def parse_salary(s):
    return int(float(re.sub(r"[^\d.]", "", str(s or 0)) or 0))


def parse_points(p):
    return float(str(p).replace(",", "")) if not pd.isna(p) else 0.0


def normalize_position(pos):
    return pos.strip().upper().replace("D/ST", "DST") if isinstance(pos, str) else ""


def parse_time(t):
    """Return hour in 24h format (int) from DraftKings-style time string."""
    if pd.isna(t):
        return None
    t = str(t).strip().upper()
    # Common variants: '1:00 PM', '1:00:00 PM', '16:25:00'
    for fmt in ["%I:%M %p", "%I:%M:%S %p", "%H:%M:%S"]:
        try:
            return datetime.strptime(t, fmt).hour
        except ValueError:
            continue
    return None


def build_player_pool(df_raw, slate):
    lowcols = {c.lower(): c for c in df_raw.columns}

    def find_col(keys):
        return next((lowcols[k] for k in keys if k in lowcols), None)

    col_map = {
        "points": find_col(["final points", "points"]),
        "player": find_col(["player"]),
        "salary": find_col(["salary"]),
        "pos": find_col(["pos", "position"]),
        "team": find_col(["team"]),
        "time": find_col(["time"]),
    }

    pool = pd.DataFrame()
    pool["player"] = df_raw[col_map["player"]].astype(str)
    pool["salary"] = df_raw[col_map["salary"]].apply(parse_salary)
    pool["pos"] = df_raw[col_map["pos"]].apply(normalize_position)
    pool["points"] = df_raw[col_map["points"]].apply(parse_points)
    pool["team"] = df_raw[col_map["team"]]
    pool["time"] = df_raw[col_map["time"]]
    pool["hour"] = pool["time"].apply(parse_time)
    pool = pool[(pool["salary"] > 0) | (pool["pos"] == "DST")].reset_index(drop=True)
    pool["id"] = pool.index.astype(str)

    # --- Fix: Correct time filtering ---
    slate = slate.upper().strip()
    if slate == "1PM":
        pool = pool[pool["hour"].between(12, 14, inclusive="both")]  # covers 12–2pm
    elif slate == "4PM":
        pool = pool[pool["hour"].between(15, 17, inclusive="both")]  # covers 3–5pm

    print(f"Slate {slate}: {len(pool)} players kept")
    return pool


def solve_lineup(pool, roster_req, flex_eligible, flex_slots, salary_cap, exclude_list=None, stack_team=None):
    prob = pulp.LpProblem("DK_Lineup", pulp.LpMaximize)
    x = {r.id: pulp.LpVariable(f"x_{r.id}", cat="Binary") for r in pool.itertuples()}
    prob += pulp.lpSum([r.points * x[r.id] for r in pool.itertuples()])
    prob += pulp.lpSum([r.salary * x[r.id] for r in pool.itertuples()]) <= salary_cap

    total_slots = sum(roster_req.values()) + flex_slots
    prob += pulp.lpSum([x[r.id] for r in pool.itertuples()]) == total_slots

    for pos, count in roster_req.items():
        pos_ids = [r.id for r in pool.itertuples() if r.pos == pos]
        prob += pulp.lpSum([x[i] for i in pos_ids]) >= count

    flex_ids = [r.id for r in pool.itertuples() if r.pos in flex_eligible]
    base_flex_required = sum(count for p, count in roster_req.items() if p in flex_eligible)
    prob += pulp.lpSum([x[i] for i in flex_ids]) >= base_flex_required + flex_slots

    if stack_team and stack_team.upper() != "NONE":
        team_rows = [r for r in pool.itertuples() if str(r.team).upper() == stack_team.upper()]
        if team_rows:
            team_ids = [r.id for r in team_rows]
            team_qbs = [r.id for r in team_rows if r.pos == "QB"]
            team_dsts = [r.id for r in team_rows if r.pos == "DST"]
            non_dst_ids = [i for i in team_ids if i not in team_dsts]
            prob += pulp.lpSum([x[i] for i in non_dst_ids]) == 3
            if team_qbs:
                prob += pulp.lpSum([x[i] for i in team_qbs]) >= 1

    if exclude_list:
        for prev in exclude_list:
            prob += pulp.lpSum([x[i] for i in prev]) <= total_slots - 1

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=20)
    prob.solve(solver)
    if pulp.LpStatus[prob.status] != "Optimal":
        return None

    selected_ids = [pid for pid, var in x.items() if var.value() == 1]
    sel = pool[pool["id"].isin(selected_ids)].copy()
    return {
        "selected": sel,
        "salary": sel["salary"].sum(),
        "points": sel["points"].sum(),
        "ids": selected_ids
    }


def generate_lineups(pool, num_lineups=10, stack_team=None):
    results, exclude = [], []
    for _ in range(num_lineups):
        sol = solve_lineup(pool, ROSTER_REQUIREMENTS, FLEX_ELIGIBLE, FLEX_SLOTS, SALARY_CAP, exclude, stack_team)
        if sol is None: break
        results.append(sol)
        exclude.append(sol["ids"])
    return results


# --------------------------
# Flask routes
# --------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    df_raw = fetch_csv(URL_ROSTER_CSV)
    all_teams = sorted(df_raw["Team"].dropna().unique().tolist())
    lineups = None

    if request.method == "POST":
        stack_team = request.form.get("team").strip().upper() or "NONE"
        slate = request.form.get("slate").strip().upper()
        pool = build_player_pool(df_raw, slate)
        lineups = generate_lineups(pool, NUM_LINEUPS, stack_team)

        if lineups:
            out_rows = []
            for i, sol in enumerate(lineups, start=1):
                for r in sol["selected"].itertuples():
                    out_rows.append({
                        "Lineup": i, "Player": r.player, "Pos": r.pos,
                        "Team": r.team, "Salary": r.salary, "Points": round(r.points, 2)
                    })
            pd.DataFrame(out_rows).to_csv("lineups.csv", index=False)

    return render_template("index.html", teams=all_teams, lineups=lineups)


@app.route("/download")
def download():
    return send_file("lineups.csv", as_attachment=True)


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

