#!/bin/bash

# COSTA Dataset Download Script
# Download COSTA vessel segmentation dataset from Zenodo
# NOTE: You need to obtain your own session cookie from Zenodo
# 
# Instructions:
# 1. Visit https://zenodo.org/records/11025761 in your browser
# 2. Open browser developer tools (F12) -> Network tab
# 3. Refresh the page and find the request headers
# 4. Copy your Cookie header value and replace below

COOKIE='YOUR_ZENODO_SESSION_COOKIE_HERE'
USER_AGENT='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36'
REFERER='https://zenodo.org/records/11025761'

echo "Starting ALL downloads in parallel..."

# The '&' at the end of these lines puts them in the background
curl 'https://zenodo.org/records/11025761/files/COSTA_dataset_v1.zip?download=1' \
  -H "User-Agent: $USER_AGENT" \
  -H "Referer: $REFERER" \
  -b "$COOKIE" \
  -C - \
  -o COSTA_dataset_v1.zip &

curl 'https://zenodo.org/records/11025761/files/COSTA_dataset_v1.z01?download=1' \
  -H "User-Agent: $USER_AGENT" \
  -H "Referer: $REFERER" \
  -b "$COOKIE" \
  -C - \
  -o COSTA_dataset_v1.z01 &

curl 'https://zenodo.org/records/11025761/files/COSTA_dataset_v1.z02?download=1' \
  -H "User-Agent: $USER_AGENT" \
  -H "Referer: $REFERER" \
  -b "$COOKIE" \
  -C - \
  -o COSTA_dataset_v1.z02 &

# This command waits for all background jobs to finish before exiting
wait

echo "All parallel downloads complete."