"""
Setup script for Monte Carlo Tree Search implementation.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="monte-carlo-tree-search",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A flexible Monte Carlo Tree Search implementation for optimization problems",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/monte-carlo-tree-search",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    extras_require={
        "plotting": ["matplotlib>=3.3.0"],
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.9",
            "mypy>=0.812",
        ],
    },
    keywords="monte-carlo tree-search mcts optimization ai machine-learning",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/monte-carlo-tree-search/issues",
        "Source": "https://github.com/yourusername/monte-carlo-tree-search",
        "Documentation": "https://github.com/yourusername/monte-carlo-tree-search#readme",
    },
)
