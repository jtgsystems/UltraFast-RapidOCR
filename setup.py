from setuptools import setup, find_packages

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

setup(
    name="hyper-ocr",
    version="3.0.0",
    description="Ultra-Fast Hardware-Accelerated Real-Time OCR & Screen Text Extractor",
    author="JTG Systems",
    author_email="jtgsystems@gmail.com",
    url="https://jtgsystems.com",
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "hyper-ocr=hyper_ocr.cli:main",
            "hocr=hyper_ocr.cli:main",
        ],
    },
)
