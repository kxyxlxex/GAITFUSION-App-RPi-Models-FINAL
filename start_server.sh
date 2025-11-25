#!/bin/bash

# Simple startup script for Pi Fog web server
# Run this script to start the web server

cd "$(dirname "$0")"

echo "Starting Pi Fog web server..."
python3 app.py

