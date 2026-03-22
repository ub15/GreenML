"""
00_check_system.py
Run this first to verify your environment and log hardware specs.
These specs go into Section 4.1 of your paper.
"""

import platform, os, json, subprocess
from pathlib import Path

def get_cpu_info():
    try:
        import cpuinfo
        info = cpuinfo.get_cpu_info()
        return {
            "brand":      info.get("brand_raw", "Unknown"),
            "cores_phys": info.get("count", os.cpu_count()),
            "cores_logic": os.cpu_count(),
            "hz_actual":  info.get("hz_actual_friendly", "Unknown"),
            "arch":       info.get("arch", platform.machine()),
        }
    except Exception:
        return {
            "brand":       platform.processor() or "Unknown CPU",
            "cores_phys":  os.cpu_count(),
            "cores_logic": os.cpu_count(),
            "hz_actual":   "Unknown",
            "arch":        platform.machine(),
        }

def get_ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        return "Unknown"

def is_wsl():
    try:
        with open("/proc/version") as f:
            return "microsoft" in f.read().lower()
    except Exception:
        return False

def get_tdp_estimate(cpu_brand: str) -> float:
    """
    Rough TDP lookup — update this with your actual CPU from ark.intel.com
    or amd.com/en/support/tech-docs after running this script.
    """
    brand = cpu_brand.lower()
    if "i3" in brand:    return 15.0
    if "i5" in brand:    return 28.0
    if "i7" in brand:    return 45.0
    if "i9" in brand:    return 65.0
    if "ryzen 3" in brand: return 15.0
    if "ryzen 5" in brand: return 35.0
    if "ryzen 7" in brand: return 45.0
    if "ryzen 9" in brand: return 65.0
    if "m1" in brand or "m2" in brand: return 20.0
    return 35.0  # conservative default

def check_packages():
    packages = [
        "codecarbon", "sklearn", "xgboost",
        "pandas", "numpy", "matplotlib",
        "seaborn", "rich", "tqdm"
    ]
    results = {}
    for pkg in packages:
        try:
            mod = __import__(pkg if pkg != "sklearn" else "sklearn")
            results[pkg] = getattr(mod, "__version__", "ok")
        except ImportError:
            results[pkg] = "MISSING"
    return results

def main():
    print("\n" + "="*55)
    print("  GreenML — System Check")
    print("="*55)

    cpu = get_cpu_info()
    ram = get_ram_gb()
    wsl = is_wsl()
    tdp = get_tdp_estimate(cpu["brand"])
    pkgs = check_packages()

    print(f"\n  OS         : {platform.system()} {platform.release()}")
    print(f"  WSL        : {'Yes ✓' if wsl else 'No (native Linux)'}")
    print(f"  Python     : {platform.python_version()}")
    print(f"\n  CPU        : {cpu['brand']}")
    print(f"  Cores      : {cpu['cores_phys']} physical / {cpu['cores_logic']} logical")
    print(f"  Speed      : {cpu['hz_actual']}")
    print(f"  Arch       : {cpu['arch']}")
    print(f"  RAM        : {ram} GB")
    print(f"\n  Est. TDP   : {tdp} W  ← verify at ark.intel.com or amd.com")

    print(f"\n  Packages:")
    all_ok = True
    for pkg, ver in pkgs.items():
        status = "✓" if ver != "MISSING" else "✗ MISSING"
        print(f"    {pkg:<18} {status} {ver if ver != 'MISSING' else ''}")
        if ver == "MISSING":
            all_ok = False

    # Save hardware config for experiments
    config = {
        "cpu_brand":    cpu["brand"],
        "cpu_cores":    cpu["cores_logic"],
        "cpu_tdp_w":    tdp,
        "ram_gb":       ram,
        "is_wsl":       wsl,
        "os":           f"{platform.system()} {platform.release()}",
        "python":       platform.python_version(),
    }
    Path("data/hardware_config.json").write_text(json.dumps(config, indent=2))

    print(f"\n  Hardware config saved → data/hardware_config.json")

    if not all_ok:
        print("\n  ⚠ Some packages are missing. Run: pip install -r requirements.txt")
    else:
        print("\n  All good! Run next: python3 01_run_experiments.py")

    print("\n" + "="*55)
    print("  NOTE FOR PAPER (Section 4.1):")
    print(f"  CPU: {cpu['brand']}")
    print(f"  RAM: {ram} GB | Est TDP: {tdp}W | WSL2 on Windows")
    print("  Please verify TDP at ark.intel.com and update")
    print("  data/hardware_config.json manually if needed.")
    print("="*55 + "\n")

if __name__ == "__main__":
    main()
