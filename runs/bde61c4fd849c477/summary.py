"""Produce result.txt from local committed data and measured costs."""
from study import HERE,load
from report import report
from charged import tally
import revision,gauge
import clock_probe

if __name__=="__main__":
    print((HERE/"findings.txt").read_text())
    print((HERE/"method.txt").read_text())
    print((HERE/"platform.txt").read_text())
    print((HERE/"lock.txt").read_text())
    z=load(HERE/"data.npz")
    report(z)
    if (HERE/"clock.npz").exists():
        clock_probe.report(z,load(HERE/"clock.npz"))
    for stem,addon in [("revision",revision),("gauge",gauge)]:
        path=HERE/f"{stem}.npz"
        if path.exists():
            print()
            addon.report(load(path))
    for name in ["audit","independent","validation","recheck"]:
        path=HERE/f"{name}.txt"
        if path.exists():
            print("\n"+path.read_text())
    print("\nCPU accounting for archived measurements")
    print("Preflight checks include devsuffix's failed +32 panel shape (see devsuffix-fail.txt), repaired before held returns.")
    print("No held exclusions. Smoke, devgate and replay logs archived separately.")
    total=tally(True)
    print(f"Metered total CPU {total:.3f}s")
