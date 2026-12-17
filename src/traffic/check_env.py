"""Vérifie que l'environnement est prêt :  python -m traffic.check_env"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import config


def check(label: str, ok: bool, advice: str = "") -> bool:
    print(f"  [{'OK' if ok else '!!'}] {label}" + ("" if ok else f"\n       -> {advice}"))
    return ok


def main() -> int:
    print("Vérification de l'environnement\n")
    results = []
    v = sys.version_info
    results.append(check(f"Python {v.major}.{v.minor}", (3, 10) <= (v.major, v.minor) <= (3, 11),
                         "installez Python 3.11 (PySpark 3.5 n'est pas prévu pour 3.12+)"))

    java = shutil.which("java")
    version = ""
    if java:
        out = subprocess.run([java, "-version"], capture_output=True, text=True)
        lines = (out.stderr + out.stdout).splitlines()
        version = next((line for line in lines if "version" in line), "")
    results.append(check(f"Java : {version or 'introuvable'}", bool(java) and any(
        f'"{n}' in version for n in ("11", "17", "21")),
        "installez Java 17 (Temurin) et ajoutez-le au PATH / JAVA_HOME"))

    try:
        import pyspark
        results.append(check(f"PySpark {pyspark.__version__}", pyspark.__version__.startswith("3.5")))
    except ImportError:
        results.append(check("PySpark", False, "pip install -r requirements.txt"))

    if os.name == "nt":
        hadoop = Path(os.environ.get("HADOOP_HOME", r"C:\hadoop"))
        results.append(check(f"winutils.exe dans {hadoop / 'bin'}",
                             (hadoop / "bin" / "winutils.exe").exists()
                             and (hadoop / "bin" / "hadoop.dll").exists(),
                             "voir README, section « Windows : winutils »"))

    results.append(check("Jeu de données présent", config.RAW_CSV.exists(),
                         f"placez le CSV ici : {config.RAW_CSV}"))

    print("\nTout est prêt !" if all(results) else "\nCorrigez les points marqués !! puis relancez.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
