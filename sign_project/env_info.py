"""env_info.py - writes results/environment.txt: the numbers for Table 6 (software versions) and the laptop CPU.
Run:  python env_info.py
"""
import os, platform
from importlib.metadata import version, PackageNotFoundError


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main():
    os.makedirs("results", exist_ok=True)
    lines = ["Python: " + platform.python_version(),
             "OS: " + platform.platform(),
             "CPU: " + cpu_name(),
             "CPU threads: %s" % os.cpu_count()]
    for pkg in ["mediapipe", "opencv-contrib-python", "tensorflow", "keras", "numpy", "scipy",
                "pandas", "scikit-learn", "matplotlib", "pyttsx3"]:
        try:
            lines.append("%s: %s" % (pkg, version(pkg)))
        except PackageNotFoundError:
            lines.append("%s: not installed" % pkg)
    text = "\n".join(lines)
    with open("results/environment.txt", "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
