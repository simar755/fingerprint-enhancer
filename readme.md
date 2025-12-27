# Fingerprint Image Enhancement Microservice

A FastAPI-based microservice that enhances fingerprint images by improving
contrast, clarity, and ridge visibility while maintaining a clean white background.

The service supports multiple enhancement levels and provides a fingerprint
quality score for each processed image.

---

## Features

- Fingerprint image enhancement (grayscale)
- White background masking
- Enhancement levels: `low`, `medium`, `high`
- Fingerprint quality score (0–100)
- REST API using FastAPI
- Swagger UI for testing

---

## Tech Stack

- Python 3.10+
- FastAPI
- OpenCV
- NumPy
- Pillow

---

## API Endpoints

### Health Check

