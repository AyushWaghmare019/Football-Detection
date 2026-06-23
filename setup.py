from setuptools import setup, find_packages

setup(
    name="aerial-football-detector",
    version="2.0.0",
    description="Football-only detection from aerial/broadcast footage - YOLOv8/v9 + RT-DETR, false-positive filtered",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "ultralytics>=8.2.0", "torch>=2.0.0", "torchvision>=0.15.0",
        "sahi>=0.11.19", "opencv-python>=4.8.0", "Pillow>=9.5.0",
        "numpy>=1.24.0", "PyYAML>=6.0", "tqdm>=4.65.0",
        "datasets>=2.18.0", "huggingface_hub>=0.20.0", "matplotlib>=3.7.0",
    ],
)
