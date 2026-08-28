"""
Supply Chain Risk Intelligence Framework — Dashboard Launcher
=============================================================
Launches the Streamlit dashboard in headless mode.

Usage:
    python scripts/run_dashboard.py
"""

import subprocess
import sys
import os


if __name__ == "__main__":
    app_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "src", "dashboard", "app.py",
    )

    if not os.path.exists(app_path):
        print(f"❌ Dashboard app not found at: {app_path}")
        sys.exit(1)

    print("=" * 60)
    print("  🔗 Supply Chain Risk Intelligence Framework")
    print("     Launching Dashboard …")
    print("=" * 60)
    print(f"\n📍 App path: {app_path}")
    print("🌐 Open http://localhost:8501 in your browser\n")

    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", app_path,
         "--server.headless", "true"],
    )
