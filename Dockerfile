# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set environment variables to prevent Python from writing .pyc files
# and to ensure stdout and stderr are printed directly to the terminal
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies required for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install Python dependencies
# pip install will use the --extra-index-url from requirements.txt to install PyTorch with CUDA support
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the specified application files
COPY best_model.pth ./
COPY feature_extractors.py ./
COPY inference_pipeline.py ./
COPY model_loader.py ./
COPY preprocessing.py ./
COPY yolov10m.pt ./
COPY yolov8n-pose.pt ./

# Command to run the inference pipeline
CMD ["python", "inference_pipeline.py"]

# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# ENV DEBIAN_FRONTEND=noninteractive
# ENV PYTHONDONTWRITEBYTECODE=1
# ENV PYTHONUNBUFFERED=1

# # Install Python + system deps
# RUN apt-get update && apt-get install -y \
#     python3 \
#     python3-pip \
#     libgl1 \
#     libglib2.0-0 \
#     && rm -rf /var/lib/apt/lists/*

# # Set python alias
# RUN ln -s /usr/bin/python3 /usr/bin/python

# WORKDIR /app

# COPY requirements.txt .

# # Install dependencies (GPU PyTorch will now work properly)
# RUN pip install --no-cache-dir --upgrade pip && \
#     pip install --no-cache-dir -r requirements.txt

# # Copy files
# COPY best_model.pth ./
# COPY feature_extractors.py ./
# COPY inference_pipeline.py ./
# COPY model_loader.py ./
# COPY preprocessing.py ./
# COPY yolov10m.pt ./
# COPY yolov8n-pose.pt ./

# CMD ["python", "inference_pipeline.py"]