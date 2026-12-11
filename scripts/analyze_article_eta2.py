"""Variance decomposition of each annotator panel against BOTH grouping factors.

Motivation: the paper reports eta^2 by *system* (16 groups). That is the contrast
the benchmark ranks, and the crowd panel scores ~0 on it. But eta^2 by *source
article* (100 groups) is the test of whether the crowd panel is measuring
anything at all. It is, and significantly so -- which is the empirical basis for
saying crowd annotators did a coherent task rather than producing noise.

Also reports the permutation null for both factors, because eta^2 has a
non-zero expectation under pure noise: E[eta^2] ~ (n_groups-1)/(n_items-1),
i.e. 0.009 for the system factor and 0.062 for the article factor. The crowd
panel's system-level eta^2 (0.006-0.012) sits ON that floor.

Usage: python scripts/analyze_article_eta2.py [--judge-csv results/judge/summeval_scores_Qwen25-32B.csv]
"""
import argparse, collections, csv, json, math, random, statistics

DIMS = ["coherence", "consistency", "fluency", "relevance"]
RAW = "data/raw/summeval/model_annotations.aligned.paired.jsonl"


def eta2(vals, groups):
    gm = statistics.mean(vals)
    g = collections.defaultdict(list)
    for v, gr in zip(vals, groups):
        g[gr].append(v)
    ssb = sum(len(v) * (statistics.mean(v) - gm) ** 2 for v in g.values())
    sst = sum((v - gm) ** 2 for v in vals)
    return ssb / sst


def pearson(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den


def residualise(y, x):
    """OLS residuals of y on x, used to partial log-length out of a score."""
    mx, my = statistics.mean(x), statistics.mean(y)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return [c - (my + b * (a - mx)) for a, c in zip(x, y)]


def perm_p(vals, groups, obs, iters, rng):
    hits = 0
    pool = list(vals)
    for _ in range(iters):
        rng.shuffle(pool)
        if eta2(pool, groups) >= obs:
            hits += 1
    return hits / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-csv", default="results/judge/summeval_scores_Qwen25-32B.csv")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--out", default="results/judge/variance_decomposition.csv")
    args = ap.parse_args()
    rng = random.Random(0)

    rows = [json.loads(l) for l in open(RAW)]
    article, system, length = {}, {}, {}
    panel = {"expert": collections.defaultdict(dict), "crowd": collections.defaultdict(dict)}
    for r in rows:
        k = f"summeval:{r['id']}:{r['model_id']}"
        article[k], system[k] = r["id"], r["model_id"]
        length[k] = len(r["decoded"].split())
        for d in DIMS:
            panel["expert"][k][d] = statistics.mean(float(a[d]) for a in r["expert_annotations"])
            panel["crowd"][k][d] = statistics.mean(float(a[d]) for a in r["turker_annotations"])

    judge = collections.defaultdict(dict)
    for row in csv.DictReader(open(args.judge_csv)):
        judge[row["item_id"]][row["dimension"]] = float(row["r2_ev"])
    panel["judge"] = judge

    keys = sorted(k for k in judge if k in article)
    A = [article[k] for k in keys]
    S = [system[k] for k in keys]
    LN = [math.log(length[k]) for k in keys]
    print(f"n items = {len(keys)}; {len(set(S))} systems, {len(set(A))} articles")
    print(f"eta2 null expectation: system {(len(set(S))-1)/(len(keys)-1):.3f}  "
          f"article {(len(set(A))-1)/(len(keys)-1):.3f}")
    print(f"eta2 of LOG LENGTH by system = {eta2(LN, S):.3f}\n")

    out = []
    hdr = f"{'rater':7s} {'dim':12s} {'eta2_sys':>8s} {'p':>6s} {'eta2_art':>8s} {'p':>6s} {'eta2_sys|len':>12s} {'r(x,len)':>9s}"
    print(hdr)
    for name in ("judge", "expert", "crowd"):
        for d in DIMS:
            v = [panel[name][k][d] for k in keys]
            es, ea = eta2(v, S), eta2(v, A)
            ps = perm_p(v, S, es, args.iters, rng)
            pa = perm_p(v, A, ea, args.iters, rng)
            esl = eta2(residualise(v, LN), S)
            rl = pearson(v, LN)
            print(f"{name:7s} {d:12s} {es:8.3f} {ps:6.3f} {ea:8.3f} {pa:6.3f} {esl:12.3f} {rl:+9.3f}")
            out.append(dict(rater=name, dimension=d, eta2_system=es, p_system=ps,
                            eta2_article=ea, p_article=pa,
                            eta2_system_given_length=esl, r_with_log_length=rl))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
