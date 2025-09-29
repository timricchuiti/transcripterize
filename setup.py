from setuptools import setup, find_packages

setup(
    name="transcripterize",
    version="1.0.0",
    description="Professional tool for video transcription and subtitle generation",
    author="Tim Ricchuiti",
    python_requires=">=3.8",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "rich>=12.0.0",
    ],
    entry_points={
        "console_scripts": [
            "transcripterize=transcripterize.main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
