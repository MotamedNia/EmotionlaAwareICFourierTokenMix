"""Setup configuration for Styled-GIT package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="styled-git-emotion-captioning",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Emotion-conditioned image captioning with CLIP encoder and Fourier token mixing",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/styled-git-emotion-captioning",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0",
        "transformers>=4.20.0",
        "pandas>=1.3.0",
        "pillow>=9.0.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "tqdm>=4.62.0",
        "sentence-transformers>=2.2.0",
        "nltk>=3.6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "black>=21.12b0",
            "flake8>=4.0.0",
            "isort>=5.10.0",
        ],
        "wavelet": [
            "pytorch-wavelets>=1.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "styled-git-train=train:main",
            "styled-git-infer=inference:demo_single_image",
        ],
    },
)

