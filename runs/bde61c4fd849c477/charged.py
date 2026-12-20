"""Total CPU charge from early self+child meters and GNU time."""
from pathlib import Path
import re

D=Path(__file__).resolve().parent

def tally(verbose=False):
    part=0.
    for name in ["devprefix","devprefix2","train"]:
        records=(D/f"{name}.txt").read_text().splitlines()
        fields=records[-1].split()
        cpu=float(fields[2])+float(fields[4])
        part+=cpu
        if verbose:
            print(name,"CPU including children",cpu,"RSS KiB self and largest child",fields[7],fields[9])
    smoke=(D/"smoke.txt").read_text()
    cpu=sum(float(re.search(key+r"([0-9.]+)",smoke)[1]) for key in ["CPU self ","ru_utime=","ru_stime="])
    if verbose:
        print("smoke CPU including children",cpu)
    part+=cpu
    for row in (D/"times.txt").read_text().splitlines():
        if row.startswith("Command"):
            continue
        name,user,system,wall,rss,exitcode=row.split()
        cpu=float(user)+float(system)
        part+=cpu
        if verbose:
            print(f"{name} CPU {cpu:.2f} wall {wall} maxRSS KiB {rss} exit {exitcode}")
    return part

if __name__=="__main__":
    total=tally(True)
    print(f"Measured CPU seconds {total:.3f}, unspent from 3050 before overhead charge {3050-total:.3f}")
