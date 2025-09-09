"""
Setup script for the Enhanced Customer Churn Prediction Application
"""

from setuptools import setup, find_packages

with open("README_ENHANCED.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="enhanced-churn-prediction",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Enhanced Customer Churn Prediction Application with ML and Analytics",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/areen1608/churnproject",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Business",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial :: Investment",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
    },
    entry_points={
        "console_scripts": [
            "run-churn-app=enhanced_churn_app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.csv", "*.md", "*.txt", "*.yml", "*.yaml"],
    },
    project_urls={
        "Bug Reports": "https://github.com/areen1608/churnproject/issues",
        "Source": "https://github.com/areen1608/churnproject",
        "Documentation": "https://github.com/areen1608/churnproject/blob/main/README_ENHANCED.md",
    },
)
