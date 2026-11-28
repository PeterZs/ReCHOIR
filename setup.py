import setuptools

setuptools.setup(
    name="rechoir-pkg",
    version="1.0.0",
    author="Chaelin Kim",
    author_email="chaelin.kim@kaist.ac.kr",
    description="ReCHOIR: Contact-guided Human Object Interaction Retargeting to Diverse Characters",
    long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    python_requires=">=3.8",
)
