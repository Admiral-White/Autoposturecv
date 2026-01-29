from setuptools import setup, find_packages
import os

# Read requirements from file
with open('requirements.txt', 'r') as f:
    requirements = f.read().splitlines()

# Read README for long description
with open('README.md', 'r', encoding='utf-8') as f:
    long_description = f.read()

setup(
    name="autoposturecv",
    version="1.0.0",
    author="Mkpouto Okon & Michael Inyang",
    author_email="your.email@example.com",
    description="Computer Vision System for Automotive Repair Posture Assessment",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/autoposturecv",
    packages=find_packages(include=['src', 'src.*']),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Medical Science Apps",
        "Topic :: Scientific/Engineering :: Image Processing",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "autoposturecv=scripts.cli:main",
            "apcv-analyze=scripts.cli:analyze_video",
            "apcv-batch=scripts.cli:batch_process",
            "apcv-report=scripts.cli:generate_report",
        ],
    },
    include_package_data=True,
    package_data={
        "autoposturecv": [
            "config/*.yaml",
            "config/*.json",
            "docs/*.md"
        ],
    },
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=4.0.0',
            'black>=23.0.0',
            'flake8>=6.0.0',
            'mypy>=1.0.0',
        ],
        'docs': [
            'sphinx>=7.0.0',
            'sphinx-rtd-theme>=1.0.0',
            'nbsphinx>=0.9.0',
        ],
    },
    project_urls={
        "Bug Reports": "https://github.com/yourusername/autoposturecv/issues",
        "Source": "https://github.com/yourusername/autoposturecv",
        "Documentation": "https://github.com/yourusername/autoposturecv/docs",
    },
)