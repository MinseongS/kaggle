"""Daily LB tracker: snapshot cuts (#1, #10, gold, silver, bronze, my rank) and project them to the deadline.
Kaggle medal rule (1000+ teams): gold = top 10 + 0.2%, silver = top 5%, bronze = top 10%."""
import csv, datetime as dt, glob, json, os, subprocess, sys, tempfile, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HIST = os.path.join(ROOT, 'automation', 'lb_history.csv')
DEADLINE = dt.datetime(2027, 1, 28, 23, 59)
ME = os.environ.get("KAGGLE_TEAM", "mins00")

def snapshot():
    d = tempfile.mkdtemp()
    subprocess.run(['kaggle', 'competitions', 'leaderboard', 'santa-2026', '--download', '-p', d], check=True, capture_output=True)
    for z in glob.glob(d + '/*.zip'): zipfile.ZipFile(z).extractall(d)
    rows = list(csv.DictReader(open(glob.glob(d + '/*.csv')[0])))
    sk = [k for k in rows[0] if 'core' in k][0]
    sc = sorted(float(r[sk]) for r in rows)
    n = len(sc)
    g, s, b = 10 + int(n * 0.002), int(n * 0.05), int(n * 0.10)
    mine = [r for r in rows if ME.lower() in [u.strip().lower() for u in r.get('TeamMemberUserNames', '').split(',')]]
    my = float(mine[0][sk]) if mine else None
    rk = [k for k in rows[0] if k.lower().lstrip('\ufeff') == 'rank']
    my_rank = int(mine[0][rk[0]]) if mine and rk else None
    return dict(utc=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime('%Y-%m-%d %H:%M'), teams=n, first=sc[0], tenth=sc[9],
                gold_rank=g, gold=sc[g - 1], silver_rank=s, silver=sc[s - 1], bronze_rank=b, bronze=sc[b - 1],
                mine=my, my_rank=my_rank)

def project(hist, key):
    pts = [(dt.datetime.strptime(h['utc'], '%Y-%m-%d %H:%M'), float(h[key])) for h in hist if h.get(key)]
    pts = [p for p in pts if p[0] >= pts[-1][0] - dt.timedelta(days=7)]
    if len(pts) < 2 or (pts[-1][0] - pts[0][0]).total_seconds() < 6 * 3600: return None
    t0 = pts[0][0]; xs = [(p[0] - t0).total_seconds() / 86400 for p in pts]; ys = [p[1] for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-9, sum((x - mx) ** 2 for x in xs))
    days_left = (DEADLINE - pts[-1][0]).total_seconds() / 86400
    # improvement decelerates (public: power law); damp linear extrapolation by 0.5 as central, report both
    return slope, ys[-1] + slope * days_left, ys[-1] + 0.5 * slope * days_left

def main():
    snap = snapshot()
    exists = os.path.exists(HIST)
    with open(HIST, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(snap)); 
        if not exists: w.writeheader()
        w.writerow(snap)
    hist = list(csv.DictReader(open(HIST)))
    print(f"[{snap['utc']} UTC] teams {snap['teams']} | #1 {snap['first']:.0f} | #10 {snap['tenth']:.0f} | "
          f"gold(#{snap['gold_rank']}) {snap['gold']:.0f} | silver(#{snap['silver_rank']}) {snap['silver']:.0f} | "
          f"bronze(#{snap['bronze_rank']}) {snap['bronze']:.0f} | me {snap['mine']} rank {snap['my_rank']}")
    for k in ['first', 'gold', 'silver', 'bronze']:
        p = project(hist, k)
        if p: print(f'  {k}: {p[0]:+.1f}/day → 마감 예상 {p[2]:.0f} (감속 가정) ~ {p[1]:.0f} (선형)')

if __name__ == '__main__': main()
