"""Summarize the nsys results (results/*.sqlite) created by run.sh.

Usage:
    python summarize_nsys.py                       # all results in results/
    python summarize_nsys.py results/perf_speed_custom.sqlite --top 30
    python summarize_nsys.py --kernel Softmax --kernel Embedding
    python summarize_nsys.py results/perf_speed_torch.sqlite --gemm
    python summarize_nsys.py results/perf_speed_custom_v0.1.0.sqlite --between magma_sgemmEx_kernel gemv2N_kernel
"""
import argparse
import glob
import os
import sqlite3

KERNEL_QUERY = """
select s.value, count(*), sum(k.end - k.start), avg(k.end - k.start), max(d.value like '%gemm%')
from CUPTI_ACTIVITY_KIND_KERNEL k
join StringIds s on s.id = k.shortName
join StringIds d on d.id = k.demangledName
group by s.value order by 3 desc
"""

SEQUENCE_QUERY = """
select s.value, k.end - k.start
from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName
order by k.start
"""

API_QUERY = """
select s.value, count(*), sum(r.end - r.start)
from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id = r.nameId
where s.value like 'cudaMalloc%' or s.value like 'cudaFree%'
group by s.value order by s.value
"""


def summarize_between(db, start, end):
    """sum the kernels launched after the last `start` kernel, up to and including the next `end` kernel"""
    sections = []
    current = None
    for name, duration in db.execute(SEQUENCE_QUERY):
        if name == start:
            current = [0, 0]
        elif name == end and current is not None:
            current[0] += duration
            current[1] += 1
            sections.append(current)
            current = None
        elif current is not None:
            current[0] += duration
            current[1] += 1
    if not sections:
        print(f"after {start} to {end}: no section found")
        return
    total = sum(t for t, _ in sections)
    launches = sum(n for _, n in sections) / len(sections)
    print(f"after {start} to {end}: {len(sections)} sections, total {total / 1e6:.2f} ms, "
          f"avg {total / len(sections) / 1e3:.1f} us per section ({launches:.1f} kernels per section)")


def summarize(path, top, patterns, gemm_only=False, between=None):
    db = sqlite3.connect(path)
    rows = db.execute(KERNEL_QUERY).fetchall()
    total = sum(r[2] for r in rows)
    launches = sum(r[1] for r in rows)
    # cutlass GEMM kernels have a short name like "Kernel2", so the demangled name is checked
    gemm = sum(r[2] for r in rows if r[4])

    print(f"## {os.path.basename(path)}")
    print(f"GPU kernel total: {total / 1e6:.2f} ms ({launches} launches)")
    print(f"GEMM total      : {gemm / 1e6:.2f} ms ({100 * gemm / total:.1f}%)")

    # kernels to show: matched by --kernel, otherwise the top N
    if gemm_only:
        shown = [r for r in rows if r[4]]
    elif patterns:
        shown = [r for r in rows if any(p in r[0] for p in patterns)]
    else:
        shown = rows[:top]
    if shown:
        print(f"| {'kernel':<60} | {'calls':>6} | {'total [ms]':>10} | {'avg [us]':>10} | {'ratio':>6} |")
        print(f"| :{'-' * 59} | {'-' * 5}: | {'-' * 9}: | {'-' * 9}: | {'-' * 5}: |")
    for name, count, sum_ns, avg_ns, _ in shown:
        print(f"| {name[:60]:<60} | {count:>6} | {sum_ns / 1e6:>10.2f} | {avg_ns / 1e3:>10.1f} | {100 * sum_ns / total:>5.1f}% |")

    if between:
        summarize_between(db, *between)

    print("CUDA API (memory):")
    for name, count, sum_ns in db.execute(API_QUERY).fetchall():
        print(f"  {name:<24} {count:>6} calls {sum_ns / 1e6:>9.1f} ms")
    print()
    db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="sqlite files exported by nsys (default: results/perf_speed_*.sqlite)")
    parser.add_argument("--top", type=int, default=15, help="number of kernels to show (0: totals only)")
    parser.add_argument("--kernel", action="append", default=[], help="show only kernels whose name contains this string")
    parser.add_argument("--gemm", action="store_true", help="show only GEMM kernels")
    parser.add_argument("--between", nargs=2, metavar=("START", "END"),
                        help="sum the kernels after START, up to and including the next END kernel (exact kernel names), per section")
    args = parser.parse_args()

    files = args.files or sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "perf_speed_*.sqlite")))
    for path in files:
        summarize(path, args.top, args.kernel, args.gemm, args.between)


if __name__ == "__main__":
    main()
