#!/bin/bash
# COSTA 5-fold ensemble inference on 568 IXI MRA images
# Expected runtime: ~5-8 hours for 568 subjects with 5-fold ensemble
#
# Single subject test took ~34s with 1 fold, ~147 tiles
# Estimate: 568 subjects × 34s × 5 folds = ~27 hours with all folds
# With TTA (8x slower): Not recommended
# With 5-fold, no TTA: ~5-6 hours (folds share computation)

# Exit on any error  
set -e

# Activate COSTA environment
source /home/ubuntu/COSTA_model/costa_venv/bin/activate

# Set nnUNet environment variables (only RESULTS_FOLDER needed for inference)
export RESULTS_FOLDER=/home/ubuntu/COSTA_model/nnUNet_results

# Input/output directories
INPUT_DIR="/home/ubuntu/COSTA/costa_inference/costa_inputs"
OUTPUT_DIR="/home/ubuntu/COSTA/costa_inference/vessel_masks"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Create log file
LOG_FILE="/home/ubuntu/COSTA/costa_inference/inference_$(date +%Y%m%d_%H%M%S).log"

echo "========================================"
echo "COSTA Vessel Segmentation Inference"
echo "========================================"
echo "Start time: $(date)"
echo "Input: $INPUT_DIR"
echo "Input files: $(ls $INPUT_DIR/*_0000.nii.gz 2>/dev/null | wc -l) subjects"
echo "Output: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
echo ""

# Run COSTA_predict with 5-fold ensemble
# -t 99 = task ID (COSTA/Task099_COSTA)
# -m CESAR = model architecture 
# -f all = use all 5 folds for ensemble (better quality)
# -chk model_best = use best checkpoint
# --disable_tta = no test-time augmentation (saves 8x time)
#   Remove --disable_tta for highest quality but 8x slower

echo "Running COSTA_predict (5-fold ensemble, no TTA)..."
echo "Expected runtime: ~5-6 hours for 568 subjects"
echo ""

CUDA_VISIBLE_DEVICES=0 COSTA_predict \
    -i "$INPUT_DIR" \
    -o "$OUTPUT_DIR" \
    -t 99 \
    -m CESAR \
    -f 0 1 2 3 4 \
    -chk model_best \
    --disable_tta \
    --num_threads_preprocessing 4 \
    --num_threads_nifti_save 2 \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "========================================"
echo "Inference complete!"
echo "End time: $(date)"
echo "Output files: $(ls $OUTPUT_DIR/*.nii.gz 2>/dev/null | wc -l)"
echo "========================================"
