#!/usr/bin/env python3
"""
Setup script for LLM-Based Systematic Review Screening
Helps configure the environment and verify installations
"""

import os
import sys
import subprocess


def check_python_version():
    """Check if Python version is 3.8 or higher."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version.split()[0]}")
    return True


def check_pip():
    """Check if pip is installed."""
    try:
        subprocess.run(["pip", "--version"], capture_output=True, check=True)
        print("✅ pip is installed")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ pip is not installed")
        return False


def install_dependencies():
    """Install required packages from requirements.txt."""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.run(
            ["pip", "install", "-r", "requirements.txt"],
            check=True
        )
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False


def check_env_file():
    """Check if .env file exists."""
    if os.path.exists(".env"):
        print("✅ .env file found")
        return True
    else:
        print("⚠️  .env file not found")
        print("   Creating from .env.example...")
        try:
            with open(".env.example", "r") as example:
                with open(".env", "w") as env:
                    env.write(example.read())
            print("✅ Created .env file")
            print("   Please edit .env and add your API keys")
            return False
        except FileNotFoundError:
            print("❌ .env.example not found")
            return False


def check_api_keys():
    """Check if API keys are configured in environment."""
    keys = {
        "ANTHROPIC_API_KEY": False,
        "OPENAI_API_KEY": False,
        "GOOGLE_API_KEY": False
    }
    
    print("\n🔑 Checking API keys...")
    
    # Try to load from .env
    try:
        with open(".env", "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, _, value = line.partition("=")
                    if key in keys and value and "your_" not in value:
                        keys[key] = True
    except FileNotFoundError:
        pass
    
    # Check environment variables
    for key in keys:
        if os.getenv(key):
            keys[key] = True
    
    all_configured = True
    for key, configured in keys.items():
        if configured:
            print(f"✅ {key} is configured")
        else:
            print(f"❌ {key} is NOT configured")
            all_configured = False
    
    return all_configured


def create_directories():
    """Create necessary directories for data and results."""
    dirs = ["Criteria", "Questions", "Answers", "Results"]
    print("\n📁 Creating directories...")
    
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ {directory}/")
    
    return True


def verify_imports():
    """Verify that key packages can be imported."""
    print("\n🔍 Verifying package imports...")
    packages = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("tqdm", "tqdm"),
        ("anthropic", "anthropic"),
        ("openai", "openai"),
        ("google.generativeai", "google-generativeai"),
        ("transformers", "transformers"),
        ("sklearn", "scikit-learn")
    ]
    
    all_ok = True
    for import_name, package_name in packages:
        try:
            __import__(import_name)
            print(f"✅ {package_name}")
        except ImportError:
            print(f"❌ {package_name} - not installed")
            all_ok = False
    
    return all_ok


def main():
    """Run all setup checks."""
    print("=" * 60)
    print("LLM-Based Systematic Review Screening - Setup")
    print("=" * 60)
    
    checks = []
    
    # Run checks
    checks.append(("Python version", check_python_version()))
    checks.append(("pip", check_pip()))
    
    if checks[-1][1]:  # Only install if pip is available
        checks.append(("Dependencies", install_dependencies()))
        checks.append(("Package imports", verify_imports()))
    
    checks.append((".env file", check_env_file()))
    checks.append(("API keys", check_api_keys()))
    checks.append(("Directories", create_directories()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Setup Summary")
    print("=" * 60)
    
    passed = sum(1 for _, result in checks if result)
    total = len(checks)
    
    for check_name, result in checks:
        status = "✅" if result else "❌"
        print(f"{status} {check_name}")
    
    print(f"\n{passed}/{total} checks passed")
    
    if passed == total:
        print("\n🎉 Setup complete! You're ready to start screening.")
        print("\nNext steps:")
        print("1. Edit .env file with your API keys")
        print("2. Prepare your input CSV file")
        print("3. Run: python GPT_Questions.py")
    else:
        print("\n⚠️  Some checks failed. Please resolve the issues above.")
        print("\nFor help, see:")
        print("- README.md")
        print("- CONTRIBUTING.md")
        print("- https://github.com/yourusername/systematic-review-llm-screening/issues")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
