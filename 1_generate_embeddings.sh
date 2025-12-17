#!/bin/bash
# This script runs the embedding extraction process.

# --- Configuration ---
# !!! IMPORTANT !!!
# Please change IMG_DIR to the actual path of your image dataset.
IMG_DIR="/hy-tmp/data/image-database/image10w" 

# Path to your local CLIP model.
# This MUST be the path to the Hugging Face model DIRECTORY.
MODEL_PATH="/hy-tmp/data/models/CLIP-ViT-bigG-14-laion2B-39B-b160k"

# Output directory for the new database
DATABASE_DIR="/hy-tmp/workspace/milvus-image-search/database-milvus"
EMBEDDINGS_PATH="$DATABASE_DIR/embeddings-10w.pkl"

# --- Script ---
echo ">>> Step 1: Running embedding extraction..."

# It's good practice to run scripts from the project's root directory.
# This ensures that relative paths work correctly.
cd "$(dirname "$0")"

# Create database directory if it doesn't exist
mkdir -p $DATABASE_DIR

python clip_image_search/extract_embeddings.py \
    --img_dir "$IMG_DIR" \
    --save_path "$EMBEDDINGS_PATH" \
    --model_path "$MODEL_PATH" \
    --batch_size 272 \
    --num_workers 35

echo ">>> Embedding extraction finished. Results saved to $EMBEDDINGS_PATH"
echo 