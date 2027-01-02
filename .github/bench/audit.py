import os, subprocess, sys, platform, rmath
print("AUDIT rmath", rmath.__version__, platform.platform(), os.cpu_count(), flush=True)
subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core'; free -g", shell=True)
os.makedirs("/tmp/rep", exist_ok=True)
B, R = "benchmarks/", "/tmp/rep/"
def step(*a):
    p = subprocess.run([sys.executable, *a], capture_output=True, text=True, timeout=3600)
    print(f"AUDIT {' '.join(a[:1])} exit={p.returncode}", flush=True)
    if p.returncode:
        print((p.stdout + p.stderr)[-3000:], flush=True)
for name, run, report, flag in (
    ("benchmarks", "heavy/run_heavy.py", "heavy/make_report.py", "--main"),
    ("benchmarks-matrix", "heavy/run_matrix.py", "heavy/make_report_matrix.py", "--main"),
    ("benchmarks-scaling", "scaling/run_scaling.py", "scaling/make_report_scaling.py", "--in"),
    ("benchmarks-2d", "comparisons_2d/run_all.py", "comparisons_2d/make_report_2d.py", "--in"),
    ("benchmarks-3d", "comparisons_3d/run_all.py", "comparisons_3d/make_report_3d.py", "--in"),
):
    step(B + run, "--out", R + name + ".json")
    step(B + report, flag, R + name + ".json", "--out", R + name + ".md")
    if os.path.exists(R + name + ".md"):
        print(f"<<<FILE {name}.md>>>\n" + open(R + name + ".md").read() + "\n<<<END>>>", flush=True)
