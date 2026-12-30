"""Download official NEON initial characterization packages on an internet-connected computer."""
import argparse, os, getpass
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="neon_initial")
    a=p.parse_args()
    from neonutilities import zips_by_product
    token=os.environ.get("NEON_TOKEN") or getpass.getpass("NEON API token (not saved): ")
    if not token.strip(): raise SystemExit("NEON API token required. Generate one in your NEON account.")
    out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    zips_by_product("DP1.10047.001",site="all",package="expanded",
                    release="RELEASE-2024",include_provisional=False,
                    check_size=True,token=token,savepath=str(out))
    print("Downloaded files:",out)
    print("Upload the downloaded archives for horizon-level unit and schema verification.")
if __name__=="__main__": main()
